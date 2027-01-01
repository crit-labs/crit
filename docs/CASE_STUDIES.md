# More case studies

The main case studies are in the [README](../README.md#case-studies). These engines were built the same way: `Claude Opus`,
a target LLM and the `crit` repository, on [the same machine](../README.md#case-studies).

<details>
<summary><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/qwen.svg" width="16" height="16" alt="Qwen" /> <strong>[Qwen architecture] Dense, fits VRAM</strong></summary>

<br />

**Goal:** Build a bespoke engine for a dense model.
**Limit:** A budget of three candidates; quality mode `speed` with exactness `relaxed`.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

6h 30m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

263.8 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

8,812 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

142 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+2.4%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.127</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

The engine serves Qwen3.8-27B on one RTX 5090 with 200,000 tokens of context. It runs on `crit`'s own model
plugin and library plugins. The published DFlash 2 drafter proposes 7 tokens in one pass, and a round yields 4.6 tokens on average.
The last eight MLPs, the linear attention's outputs and the output head, stored in FP8, are held in NVFP4, and both
prompt GEMMs are tuned for this model's shapes.

| Candidate | What changed | Sampled decode | Prefill | TTFT | Dev time, cumulative | Agent tokens, cumulative | API equivalent, cumulative |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `crit`'s model plugin and current library plugins, drafting with the model's MTP layer (no Eval) | – | – | – | 2h 13m | 25.6M | $18.87 |
| 2 | DFlash 2 drafts 7 tokens a round, 1,024-token prompt chunks | 243.6 tok/s* | 7,862 tok/s* | 158 ms* | 3h 50m | 39.0M | $29.70 |
| 3 | FP8 matrices held in NVFP4 where the drift allows it, tuned prompt GEMMs, four lanes | 262.0 tok/s* | 8,831 tok/s* | 139 ms* | 5h 27m | 61.3M | $47.00 |
| **3, repackaged** | **The same engine on `crit`'s current plugins** | **263.8 tok/s** | **8,812 tok/s** | **142 ms** | **6h 30m** | **75.0M** | **$58.04** |

\* Timed on a WSL clock that ran about 5% fast, so these rates read about 5% low and the times 5% long. The last row's
clock was right. Its engine files measured between 263 and 276 tok/s in four Evals, so its decode is candidate 3's; the
repackaging gained on long prompts.

Measured with `crit-eval` (`crit-eval-v0.10.6`). Decode is sampled at the model's own settings (temperature 1.0, top-p
0.95, top-k 20), the geometric mean over Eval's speed cases.

- **Long context:** a prompt that fills all 200,000 tokens gets its first token after 97 s and decodes at 118 tok/s; a
  follow-up turn's first token takes 93 ms.
- **Concurrency:** 207 tok/s with one client, 309 with two, 351 with four.
- **Quality:** the worst path uses 78% of the `speed` drift budget. Re-encoding every FP8 matrix was faster still and
  missed the limit.
- **Unseen prompts:** Eval loaded this engine and candidate 2 in turn, 12 times each, on ten prompts outside the speed
  cases. This engine passed: it decoded 6.9% faster overall, and no prompt was slower. Two earlier paired runs had it
  level and 3.9% faster, so read it as no slower rather than as a sure gain.
- **What is left:** a model pass takes 16.7 ms against a 13.1 ms floor, prefill runs at 33% of its compute ceiling, and
  the 200,000-token prompt takes 97 s against a 15 s floor.

</details>

---

<details>
<summary><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/thinkingmachines.png" width="16" height="16" alt="Thinking Machines" /> <strong>[Inkling architecture] Looped MoE, fits VRAM</strong></summary>

<br />

**Goal:** Build an engine for a mixture-of-experts model that runs its middle layers several times.
**Limit:** A budget of three candidates; quality mode `speed` with exactness `relaxed`.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

4h 31m</strong>

Run time
    </td>
    <td align="center" width="16%">
      <strong>

260.1 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

8,207 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

135 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+30.5%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.11</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

The engine runs Inkling-2-Mini on one RTX 5090 with 200,000 tokens of context. The model has 24 layers and passes three
times through the middle twelve, so a token goes through 48. It runs on crit's `inkling2-loop-model` and library plugins, with
four block drafts a round (2.7 tokens a round sampled), the output head held in NVFP4 and four kernels on tables swept
for this model's shapes.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-inkling-loop.svg" width="720" alt="Inkling-2-Mini: sampled decode and prefill of each Eval-measured candidate: decode 242.1 and 260.1 tok/s, prefill 7,479 and 8,207" />
</p>

| Candidate | Sampled decode | Prefill | TTFT | Four clients | Eval |
| --- | ---: | ---: | ---: | ---: | --- |
| 3 | 242.1 | 7,479 | 146 ms | 354 | small |
| 6 | 260.1 | 8,207 | 135 ms | 369 | certified, all gates pass |

Candidate 2, the first that passed its checks, had no Eval; 1, 4 and 5 are drafts that failed a build or a check.
Side by side on held-out prompts, over 12 rounds, candidate 6 decodes 1.3% faster than candidate 3, so the speed cases
overstate the last step.

Measured with `crit-eval` (`crit-eval-v0.10.6`). Decode is sampled at temperature 1.0, the geometric mean over five of
Eval's six speed cases: agent-long's conversation is too long under this model's chat template. So the speeds are not
comparable with a result over every case.

- **By case:** code 276 tok/s, tool calls 271, long summaries 270, chat 244, math 242; a chat prompt reaches its first token in
  67 ms, and a follow-up turn served from the prompt cache in 64 ms
- **Long context:** 281 tok/s decode at 32K and 170 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first
  token in 43 s; held-out prompts in other languages and code decode at 236 tok/s
- **Concurrency:** 226 tok/s with one client, 316 with two, 369 with four
- **Quality:** the worst path (replies after 1,024-token prompts) uses 76% of the drift budget. The model is sensitive to
  rounding: the checkpoint run in plain 16-bit uses 134% on one set of texts.
- **Not measured:** tool-call validity, since Eval does not parse this chat template's format, and the run's price. Open track.
- **What is left:** decode runs at 38% of its limit and prefill at 3%. The experts carry no scales for 4-bit activations, so
  prompts multiply 16-bit ones; the faster arithmetic read 11,008 tok/s and used 115% of the drift budget.

</details>

---

<details>
<summary><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/nvidia.svg" width="16" height="16" alt="NVIDIA" /> <strong>[Dory architecture] Looped hybrid, fits VRAM</strong></summary>

<br />

**Goal:** Build an engine for an architecture crit had no model plugin for, from crit and crit-eval alone.
**Limit:** A candidate budget of three; quality mode `speed` with the [exactness setting](PLUGINS.md#exactness) `relaxed`.

<div align="center">
<table>
  <tr>
    <td align="center" width="16%">
      <strong>

4h 24m</strong>

Development time
    </td>
    <td align="center" width="16%">
      <strong>

211.9 tok/s</strong>

Sampled decode
    </td>
    <td align="center" width="16%">
      <strong>

17,435 tok/s</strong>

Prefill
    </td>
    <td align="center" width="16%">
      <strong>

107 ms</strong>

TTFT
    </td>
    <td align="center" width="16%">
      <strong>

+7.2%</strong>

Perplexity vs reference
    </td>
    <td align="center" width="16%">
      <strong>

0.09</strong>

Mean KL divergence
    </td>
  </tr>
</table>
</div>

<br />

`one-loop-drafts-nvfp4` runs Nemotron-Labs Dory 2.0 4B on one 32 GB RTX 5090 with 200,000 tokens of context, from
NVIDIA's BF16 checkpoint (revision `d6a003a0`). The model is a loop: an input block, a span of sublayers run four times
over the same weights and an output block, so its 4B parameters are 124 applications a token (56 delta-rule recurrences,
15 attentions without positions, 53 MLPs), each conditioned on where the loop stands. transformers has no class for it:
the agent ported NVIDIA's published code to have a reference and wrote `dory2-model`, in crit's library since. The weights
are re-encoded to NVFP4 as they load, prompt rows run W4A4, the KV cache FP8. The checkpoint has no draft layers, so the
model drafts for itself: one loop instead of four, over the full model's states, two tokens a round.

<p align="center">
  <img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/case-dory-loop.svg" width="720" alt="Nemotron-Labs Dory 2.0 4B: sampled decode and prefill of each measured candidate: decode from 121 to 211.9 tok/s, prefill from 11,400 to 17,435" />
</p>

| Candidate | What changed | Sampled decode | Prefill | TTFT | Dev time, cumulative | Measured by |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 3 | The new model plugin, FP8 matrices, an NVFP4 head, no drafting | 121 | 11,400 | | 1h 43m | ablation, no Eval |
| 5 | The plugin round: NVFP4 matrices with an FP8 copy for prompts, self-drafting, norms that gate and square in one launch | 212.5 | 15,240 | 109 | 3h 56m | small Eval, passes |
| 6 | Prompts multiplied in NVFP4 too (W4A4), a scale a row | 211.9 | 17,435 | 107 | 4h 22m | certified, every measured gate passes |

- **What shaped it:** on eight chat prompts self-drafting decodes at 235 tok/s against 194 without; one or three
  drafts a round are 2% slower than two. W4A4 prompt rows took 27% less time at 8,000 tokens than the FP8 copy and
  freed 7 GB. Swept kernel knobs gave under 1%.
- **The run:** 4h 24m, three budgeted candidates (1, 2 and 4 were sealed on the way and not measured), $52 at API list
  prices. Open track.

Measured with `crit-eval` (`crit-eval-v0.10.5`) at 200,000 tokens of context. Decode is sampled at the model's own
settings (temperature 1.0, top_p 0.95), the geometric mean over Eval's speed cases.

- **By case:** tool calls and long agent prompts decode at 244 and 231 tok/s, math at 221, code at 209, chat and long summaries at 189 and 185, at 2.7 tokens a round; a follow-up turn's first token takes 63 ms
- **Long context:** 183 tok/s decode at 32K and 105 tok/s at 200,000 tokens; a full 200,000-token prompt reaches its first token in 50 s; held-out prompts in other languages and code decode at 173 tok/s
- **Quality:** the worst path uses 23% of the drift budget; drafted greedy replies match plain greedy decoding token for token
- **Concurrency:** 182 tok/s with one client, 303 tok/s with two, 371 tok/s with four
- **What is left:** the engine runs the 4 loops of the checkpoint's config; its model card recommends 2, not measured here. A model pass takes 12.6 ms against a 5.1 ms floor, and prefill runs at 13% of its compute ceiling. A long prompt waits for attention, which rereads the whole context for every chunk: `prompt_precision: fp8-fp8`, new in crit since this run and not in this engine, takes a 199,000-token prompt from 39.7 to 27.4 s

</details>

---

<details>
<summary><img src="https://raw.githubusercontent.com/crit-labs/crit/main/docs/assets/icons/nvidia.svg" width="16" height="16" alt="NVIDIA" /> <strong>[Nemotron architecture] Hybrid Mamba MoE larger than VRAM, a holdout</strong></summary>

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
