# crit's technique library

Techniques and GPU kernels that make LLM inference faster or make a larger model fit, each described so that it can be
ported into any engine whose code you control. Find what you see in your engine below, read the page, port the
technique, and measure before and after on your own GPU and model: keep it only if it helps. A number on a page holds
for the GPU, model and conditions named beside it.

## By symptom

| What you see | Techniques |
| --- | --- |
| The model does not fit on the GPU | [Serving a mixture of experts whose experts do not fit the GPU](../inference/techniques/experts/expert-offload/TECHNIQUE.md); [Running a dense model that is larger than the GPU](../inference/techniques/memory/dense-layer-offload/TECHNIQUE.md); [Embedding and n-gram tables kept on disk](../inference/techniques/memory/lookup-table-rows/TECHNIQUE.md); [Running a GGUF checkpoint's matrices as they are stored](../inference/techniques/projections/gguf-projections/TECHNIQUE.md); [Running EXL3 weights at their stored bits](../kernels/techniques/projections/exl3-rows/TECHNIQUE.md); [Running GGUF weights in their stored blocks](../kernels/techniques/projections/gguf-rows/TECHNIQUE.md) |
| A mixture of experts is larger than the GPU | [Serving a mixture of experts whose experts do not fit the GPU](../inference/techniques/experts/expert-offload/TECHNIQUE.md); [Computing experts on the CPU with the GPU's exact bits](../inference/techniques/experts/host-expert-arithmetic/TECHNIQUE.md); [Joining CPU work inside a GPU stream](../kernels/techniques/experts/cpu-routes/TECHNIQUE.md); [An expert cache that plans and fills itself on the GPU](../kernels/techniques/experts/expert-directory/TECHNIQUE.md); [4-bit expert products with the same bits on every processor](../kernels/techniques/experts/int-block-experts/TECHNIQUE.md) |
| The KV cache of a long context does not fit on the GPU | [Paged KV cache with cheap rollback and forks](../inference/techniques/attention/attention-state/TECHNIQUE.md); [Attention split into parts and merged exactly](../inference/techniques/attention/partitioned-attention/TECHNIQUE.md); [Undoing rejected drafts in recurrent layers](../inference/techniques/recurrence/recurrent-state-recovery/TECHNIQUE.md); [A kernel for latent attention over compressed rows](../kernels/techniques/attention/latent-attention/TECHNIQUE.md) |
| Decode is slow: too few tokens per second | [Running routed experts grouped, from one block of bytes an expert](../inference/techniques/experts/grouped-experts/TECHNIQUE.md); [Finding and replacing the small operations between matrix products](../inference/techniques/norms/fused-norms/TECHNIQUE.md); [Running a GGUF checkpoint's matrices as they are stored](../inference/techniques/projections/gguf-projections/TECHNIQUE.md); [Layers with several state updates a token, on kernels for one](../inference/techniques/recurrence/householder-recurrence/TECHNIQUE.md); [Undoing rejected drafts in recurrent layers](../inference/techniques/recurrence/recurrent-state-recovery/TECHNIQUE.md); [Published drafters that read the model's hidden states](../inference/techniques/speculation/hidden-state-drafters/TECHNIQUE.md); [Drafting by copying, and the rule for accepting drafts](../inference/techniques/speculation/mtp-decode/TECHNIQUE.md); [A kernel for latent attention over compressed rows](../kernels/techniques/attention/latent-attention/TECHNIQUE.md); [Attention kernels over a paged KV cache](../kernels/techniques/attention/paged-kv-attention/TECHNIQUE.md); [A kernel for routed experts read as stored](../kernels/techniques/experts/grouped-experts/TECHNIQUE.md); [Top-k expert routing in one kernel](../kernels/techniques/experts/topk-routing/TECHNIQUE.md); [Fusing the small operations between matrix products](../kernels/techniques/norms/fused-norms/TECHNIQUE.md); [Multiplying a few rows by stored weights, read once](../kernels/techniques/projections/decode-gemv/TECHNIQUE.md); [Running EXL3 weights at their stored bits](../kernels/techniques/projections/exl3-rows/TECHNIQUE.md); [Running GGUF weights in their stored blocks](../kernels/techniques/projections/gguf-rows/TECHNIQUE.md); [Decode rows on tensor cores, with one summation order for any row count](../kernels/techniques/projections/mma-rows/TECHNIQUE.md); [Kernels for recurrent layers: gated delta, state-space and short convolutions](../kernels/techniques/recurrence/recurrent-scans/TECHNIQUE.md) |
| Prompt processing is slow: the first token takes long | [Running routed experts grouped, from one block of bytes an expert](../inference/techniques/experts/grouped-experts/TECHNIQUE.md); [Saving and restoring the state of a prompt prefix](../inference/techniques/memory/checkpoint-storage/TECHNIQUE.md); [Choosing the arithmetic and the kernel for quantized matrices](../inference/techniques/projections/quantized-projections/TECHNIQUE.md); [Attention kernels over a paged KV cache](../kernels/techniques/attention/paged-kv-attention/TECHNIQUE.md); [Selecting the keys of a sparse attention on the GPU](../kernels/techniques/attention/sparse-indexer/TECHNIQUE.md); [A kernel for routed experts read as stored](../kernels/techniques/experts/grouped-experts/TECHNIQUE.md); [A 16-bit prompt product whose rows do not depend on the batch](../kernels/techniques/projections/fixed-tile-gemm/TECHNIQUE.md); [FP8 products that give decode and prompts the same bits](../kernels/techniques/projections/fp8-block-rows/TECHNIQUE.md); [Decode rows on tensor cores, with one summation order for any row count](../kernels/techniques/projections/mma-rows/TECHNIQUE.md); [Kernels for recurrent layers: gated delta, state-space and short convolutions](../kernels/techniques/recurrence/recurrent-scans/TECHNIQUE.md) |
| Speed drops as the context grows | [Paged KV cache with cheap rollback and forks](../inference/techniques/attention/attention-state/TECHNIQUE.md); [Attention split into parts and merged exactly](../inference/techniques/attention/partitioned-attention/TECHNIQUE.md); [A kernel for latent attention over compressed rows](../kernels/techniques/attention/latent-attention/TECHNIQUE.md); [Attention kernels over a paged KV cache](../kernels/techniques/attention/paged-kv-attention/TECHNIQUE.md); [Selecting the keys of a sparse attention on the GPU](../kernels/techniques/attention/sparse-indexer/TECHNIQUE.md) |
| Matrix products take most of the GPU's time | [Choosing the arithmetic and the kernel for quantized matrices](../inference/techniques/projections/quantized-projections/TECHNIQUE.md); [Multiplying a few rows by stored weights, read once](../kernels/techniques/projections/decode-gemv/TECHNIQUE.md); [A 16-bit prompt product whose rows do not depend on the batch](../kernels/techniques/projections/fixed-tile-gemm/TECHNIQUE.md); [FP8 products that give decode and prompts the same bits](../kernels/techniques/projections/fp8-block-rows/TECHNIQUE.md); [Decode rows on tensor cores, with one summation order for any row count](../kernels/techniques/projections/mma-rows/TECHNIQUE.md) |
| Many small operations between the matrix products take GPU time | [Running routed experts grouped, from one block of bytes an expert](../inference/techniques/experts/grouped-experts/TECHNIQUE.md); [Finding and replacing the small operations between matrix products](../inference/techniques/norms/fused-norms/TECHNIQUE.md); [A kernel for routed experts read as stored](../kernels/techniques/experts/grouped-experts/TECHNIQUE.md); [Top-k expert routing in one kernel](../kernels/techniques/experts/topk-routing/TECHNIQUE.md); [Fusing the small operations between matrix products](../kernels/techniques/norms/fused-norms/TECHNIQUE.md); [One launch for each unusual row operation](../kernels/techniques/norms/row-ops/TECHNIQUE.md) |
| The GPU waits for the CPU between steps or layers | [Serving a mixture of experts whose experts do not fit the GPU](../inference/techniques/experts/expert-offload/TECHNIQUE.md); [Embedding and n-gram tables kept on disk](../inference/techniques/memory/lookup-table-rows/TECHNIQUE.md); [Sampling and verifying drafts on the GPU](../inference/techniques/sampling/token-sampling/TECHNIQUE.md); [A whole speculative round on the GPU](../inference/techniques/speculation/device-speculative-round/TECHNIQUE.md); [Joining CPU work inside a GPU stream](../kernels/techniques/experts/cpu-routes/TECHNIQUE.md); [An expert cache that plans and fills itself on the GPU](../kernels/techniques/experts/expert-directory/TECHNIQUE.md); [Sampling kernels: the whole sampling law on the GPU](../kernels/techniques/sampling/token-sampling/TECHNIQUE.md) |
| Speculative decoding gains little: drafts cost too much or are rejected | [Paged KV cache with cheap rollback and forks](../inference/techniques/attention/attention-state/TECHNIQUE.md); [Undoing rejected drafts in recurrent layers](../inference/techniques/recurrence/recurrent-state-recovery/TECHNIQUE.md); [Structured output together with speculative decoding](../inference/techniques/sampling/token-constraints/TECHNIQUE.md); [Sampling and verifying drafts on the GPU](../inference/techniques/sampling/token-sampling/TECHNIQUE.md); [A whole speculative round on the GPU](../inference/techniques/speculation/device-speculative-round/TECHNIQUE.md); [Verifying a tree of drafts](../inference/techniques/speculation/draft-trees/TECHNIQUE.md); [Drafting with part of the output head](../inference/techniques/speculation/draft-vocabulary-subset/TECHNIQUE.md); [Published drafters that read the model's hidden states](../inference/techniques/speculation/hidden-state-drafters/TECHNIQUE.md); [Drafting by copying, and the rule for accepting drafts](../inference/techniques/speculation/mtp-decode/TECHNIQUE.md); [Kernels for recurrent layers: gated delta, state-space and short convolutions](../kernels/techniques/recurrence/recurrent-scans/TECHNIQUE.md); [Sampling kernels: the whole sampling law on the GPU](../kernels/techniques/sampling/token-sampling/TECHNIQUE.md) |
| The checkpoint's quantized format has no kernel, or is converted before it runs | [Running routed experts grouped, from one block of bytes an expert](../inference/techniques/experts/grouped-experts/TECHNIQUE.md); [Checking a checkpoint before loading it](../inference/techniques/memory/model-import-audit/TECHNIQUE.md); [Running a GGUF checkpoint's matrices as they are stored](../inference/techniques/projections/gguf-projections/TECHNIQUE.md); [Choosing the arithmetic and the kernel for quantized matrices](../inference/techniques/projections/quantized-projections/TECHNIQUE.md); [Layers with several state updates a token, on kernels for one](../inference/techniques/recurrence/householder-recurrence/TECHNIQUE.md); [Multiplying a few rows by stored weights, read once](../kernels/techniques/projections/decode-gemv/TECHNIQUE.md); [Running EXL3 weights at their stored bits](../kernels/techniques/projections/exl3-rows/TECHNIQUE.md); [FP8 products that give decode and prompts the same bits](../kernels/techniques/projections/fp8-block-rows/TECHNIQUE.md); [Running GGUF weights in their stored blocks](../kernels/techniques/projections/gguf-rows/TECHNIQUE.md) |
| The same request gives other tokens alone, in a batch or with drafting | [Computing experts on the CPU with the GPU's exact bits](../inference/techniques/experts/host-expert-arithmetic/TECHNIQUE.md); [Finding and replacing the small operations between matrix products](../inference/techniques/norms/fused-norms/TECHNIQUE.md); [Choosing the arithmetic and the kernel for quantized matrices](../inference/techniques/projections/quantized-projections/TECHNIQUE.md); [Sampling and verifying drafts on the GPU](../inference/techniques/sampling/token-sampling/TECHNIQUE.md); [A whole speculative round on the GPU](../inference/techniques/speculation/device-speculative-round/TECHNIQUE.md); [Attention kernels over a paged KV cache](../kernels/techniques/attention/paged-kv-attention/TECHNIQUE.md); [A kernel for routed experts read as stored](../kernels/techniques/experts/grouped-experts/TECHNIQUE.md); [4-bit expert products with the same bits on every processor](../kernels/techniques/experts/int-block-experts/TECHNIQUE.md); [Fusing the small operations between matrix products](../kernels/techniques/norms/fused-norms/TECHNIQUE.md); [A 16-bit prompt product whose rows do not depend on the batch](../kernels/techniques/projections/fixed-tile-gemm/TECHNIQUE.md); [FP8 products that give decode and prompts the same bits](../kernels/techniques/projections/fp8-block-rows/TECHNIQUE.md); [Decode rows on tensor cores, with one summation order for any row count](../kernels/techniques/projections/mma-rows/TECHNIQUE.md); [Pinning one library algorithm, so a prompt row does not depend on the prompt's length](../kernels/techniques/projections/pinned-gemm/TECHNIQUE.md) |
| The output is wrong although the model loads | [Checked loading of tensor regions](../inference/techniques/memory/artifact-loading/TECHNIQUE.md); [Checking a checkpoint before loading it](../inference/techniques/memory/model-import-audit/TECHNIQUE.md) |
| Prompts that share a beginning are computed again | [Paged KV cache with cheap rollback and forks](../inference/techniques/attention/attention-state/TECHNIQUE.md); [Saving and restoring the state of a prompt prefix](../inference/techniques/memory/checkpoint-storage/TECHNIQUE.md) |
| Loading the model is slow or needs too much memory | [Checked loading of tensor regions](../inference/techniques/memory/artifact-loading/TECHNIQUE.md) |
| Structured output breaks or slows generation | [Structured output together with speculative decoding](../inference/techniques/sampling/token-constraints/TECHNIQUE.md) |
| Sampling takes a visible share of each step | [Sampling and verifying drafts on the GPU](../inference/techniques/sampling/token-sampling/TECHNIQUE.md); [Sampling kernels: the whole sampling law on the GPU](../kernels/techniques/sampling/token-sampling/TECHNIQUE.md) |

## Inference techniques

### Inference techniques: attention

- [Paged KV cache with cheap rollback and forks](../inference/techniques/attention/attention-state/TECHNIQUE.md): Keep keys and values in fixed-size pages with a page table per sequence, so that sequences grow without copies, share prefixes, and drop rejected speculative tokens by moving a length.
- [Attention split into parts and merged exactly](../inference/techniques/attention/partitioned-attention/TECHNIQUE.md): Split a sequence's keys into disjoint parts, attend each part separately, and merge the partial outputs by their log-sum-exps into the output that attention over all keys would give.

### Inference techniques: experts

- [Serving a mixture of experts whose experts do not fit the GPU](../inference/techniques/experts/expert-offload/TECHNIQUE.md): Keep the experts routed most recently in GPU memory, every expert in host memory (or on disk), and serve each miss by whichever is quicker on the machine: a copy over the link, or the CPU computing it.
- [Running routed experts grouped, from one block of bytes an expert](../inference/techniques/experts/grouped-experts/TECHNIQUE.md): Store each expert as one contiguous block, find it through a table, group a layer's routes by expert on the GPU, and compute each expert once for all the tokens routed to it.
- [Computing experts on the CPU with the GPU's exact bits](../inference/techniques/experts/host-expert-arithmetic/TECHNIQUE.md): Fix the order of every multiplication and addition of an expert, and implement that order on both processors, so that moving an expert between CPU and GPU never changes a token.

### Inference techniques: memory

- [Checked loading of tensor regions](../inference/techniques/memory/artifact-loading/TECHNIQUE.md): Read exactly the byte ranges of the tensors you need from a weight file, check each against its recorded digest, and keep source and destination alive until an asynchronous copy to the GPU has finished.
- [Saving and restoring the state of a prompt prefix](../inference/techniques/memory/checkpoint-storage/TECHNIQUE.md): Store everything a model needs to continue after a prefix (KV cache, recurrent states, draft state) under the exact tokens that made it, and restore the longest usable prefix instead of computing it again.
- [Running a dense model that is larger than the GPU](../inference/techniques/memory/dense-layer-offload/TECHNIQUE.md): Give each layer one of three places (GPU, streamed from host memory, or computed on the CPU), predict the step time of each plan from bandwidths measured on the machine, and keep the plan that measures fastest.
- [Embedding and n-gram tables kept on disk](../inference/techniques/memory/lookup-table-rows/TECHNIQUE.md): Read only the table rows a token needs, with random-access reads in parallel, so that a large lookup table takes no GPU memory and little host memory.
- [Checking a checkpoint before loading it](../inference/techniques/memory/model-import-audit/TECHNIQUE.md): Compare the tensor names, shapes and stored types in a Safetensors checkpoint's headers with exactly what the engine will use, before any weight is read.

### Inference techniques: norms

- [Finding and replacing the small operations between matrix products](../inference/techniques/norms/fused-norms/TECHNIQUE.md): List the elementwise steps of a layer, give each one a fused call with a clear contract, and check that no token's result depends on its batch.

### Inference techniques: projections

- [Running a GGUF checkpoint's matrices as they are stored](../inference/techniques/projections/gguf-projections/TECHNIQUE.md): Load GGUF tensors without expanding them, multiply decode rows directly on the stored blocks, and choose separately how prompts are multiplied.
- [Choosing the arithmetic and the kernel for quantized matrices](../inference/techniques/projections/quantized-projections/TECHNIQUE.md): For each stored matrix, decide what decode rows and prompt rows multiply and which kernel runs them, so that both are fast and their results agree as closely as your engine needs.

### Inference techniques: recurrence

- [Layers with several state updates a token, on kernels for one](../inference/techniques/recurrence/householder-recurrence/TECHNIQUE.md): Run a DeltaProduct layer, which applies several gated delta updates for each token, on an ordinary delta-rule kernel by giving it a longer sequence of sub-tokens.
- [Undoing rejected drafts in recurrent layers](../inference/techniques/recurrence/recurrent-state-recovery/TECHNIQUE.md): Use speculative decoding on models with recurrent layers without saving the state after every drafted token: keep the state before the round and the small inputs of each step, and replay the accepted ones.

### Inference techniques: sampling

- [Structured output together with speculative decoding](../inference/techniques/sampling/token-constraints/TECHNIQUE.md): Keep JSON, regex and grammar constraints exact when drafts are verified by sampling: mask first, filter second, and use the masked laws of both models.
- [Sampling and verifying drafts on the GPU](../inference/techniques/sampling/token-sampling/TECHNIQUE.md): Give every request its full sampling settings on the GPU, with random numbers computed from the seed and the output position, so that sampled requests can use speculative decoding and still follow the model's own distribution.

### Inference techniques: speculation

- [A whole speculative round on the GPU](../inference/techniques/speculation/device-speculative-round/TECHNIQUE.md): Draft, verify, accept and update the state in one recorded launch, and let the CPU wait once a round instead of once a token.
- [Verifying a tree of drafts](../inference/techniques/speculation/draft-trees/TECHNIQUE.md): Draft several alternatives at each step and check them all in one pass, so that a wrong first guess does not end the round if the second guess was right.
- [Drafting with part of the output head](../inference/techniques/speculation/draft-vocabulary-subset/TECHNIQUE.md): Let the drafter score only the most frequent tokens, using those rows of the model's own output head, while verification keeps the full vocabulary.
- [Published drafters that read the model's hidden states](../inference/techniques/speculation/hidden-state-drafters/TECHNIQUE.md): Connect a drafter of the EAGLE-3, DFlash or DSpark kind to your engine: which hidden states it reads, which token goes with which position, and when to stop drafting.
- [Drafting by copying, and the rule for accepting drafts](../inference/techniques/speculation/mtp-decode/TECHNIQUE.md): Guess the next tokens by finding where the text's last few tokens occurred before and copying what followed, then let the model verify all of them in one pass.

## Kernels

### Kernels: attention

- [A kernel for latent attention over compressed rows](../kernels/techniques/attention/latent-attention/TECHNIQUE.md): Serve multi-head latent attention directly from its compressed cache: one row a position, read once, used for both scores and values.
- [Attention kernels over a paged KV cache](../kernels/techniques/attention/paged-kv-attention/TECHNIQUE.md): Read a cache kept in small pages, in 16 bits or as FP8, INT8 or NVFP4, with kernels for decode rows, speculative windows and prompt chunks whose results do not depend on the tokens beside them.
- [Selecting the keys of a sparse attention on the GPU](../kernels/techniques/attention/sparse-indexer/TECHNIQUE.md): Score every compressed key for each token on the matrix units, then find the k best with a radix select instead of a sort.

### Kernels: experts

- [Joining CPU work inside a GPU stream](../kernels/techniques/experts/cpu-routes/TECHNIQUE.md): Two small kernels hand a layer's CPU share to host threads and collect the answer, inside the GPU's own stream, so that a recorded CUDA graph can contain the exchange.
- [An expert cache that plans and fills itself on the GPU](../kernels/techniques/experts/expert-directory/TECHNIQUE.md): One kernel looks up a layer's routed experts, decides which to admit and evict, and lists the copies; a second kernel makes them. The host is never asked.
- [A kernel for routed experts read as stored](../kernels/techniques/experts/grouped-experts/TECHNIQUE.md): Group a layer's routes by expert on the GPU and compute gate, up, activation and down for all of them in a few launches, from BF16, FP8, NVFP4, MXFP4 or INT4 experts.
- [4-bit expert products with the same bits on every processor](../kernels/techniques/experts/int-block-experts/TECHNIQUE.md): Kernels for 4-bit weights and 4-bit or 8-bit activations in which the block sums are exact integers, so GPU decode, GPU prompts and a CPU give identical results.
- [Top-k expert routing in one kernel](../kernels/techniques/experts/topk-routing/TECHNIQUE.md): Compute a router's scores, pick the top k experts and weight them in a single launch, one warp a token.

### Kernels: norms

- [Fusing the small operations between matrix products](../kernels/techniques/norms/fused-norms/TECHNIQUE.md): Write each chain of elementwise operations (norms, rotary positions, gates, sums of streams) as one kernel that reads its inputs once.
- [One launch for each unusual row operation](../kernels/techniques/norms/row-ops/TECHNIQUE.md): Single kernels for the operations newer architectures put between their matrix products: head clipping, sink gates, hashed n-gram rows, attention over depth, low-rank gates and dynamic convolutions.

### Kernels: projections

- [Multiplying a few rows by stored weights, read once](../kernels/techniques/projections/decode-gemv/TECHNIQUE.md): Matrix products of 1 to 16 activation rows with NVFP4, FP8, MXFP8, BF16 or INT4 weights, decoded on the fly, at about the speed the weights can be read.
- [Running EXL3 weights at their stored bits](../kernels/techniques/projections/exl3-rows/TECHNIQUE.md): Multiply directly by trellis-coded weights of 1 to 8 bits, decoding each tile once inside the product.
- [A 16-bit prompt product whose rows do not depend on the batch](../kernels/techniques/projections/fixed-tile-gemm/TECHNIQUE.md): A dense BF16 or FP16 matrix product with fixed tiles and one pass over the inputs whatever the number of rows, at about cuBLAS's speed.
- [FP8 products that give decode and prompts the same bits](../kernels/techniques/projections/fp8-block-rows/TECHNIQUE.md): Products of FP8 weights and FP8 activations, both with block scales, in one summation order shared by a decode kernel and a prompt kernel, with faster prompt kernels beside them for engines that do not need identical bits.
- [Running GGUF weights in their stored blocks](../kernels/techniques/projections/gguf-rows/TECHNIQUE.md): Matrix products straight from GGUF's block formats, with activations quantized to 8 bits a block and one summation order for decode, prompts and experts.
- [Decode rows on tensor cores, with one summation order for any row count](../kernels/techniques/projections/mma-rows/TECHNIQUE.md): Products of 1 to 64 rows with quantized weights on the GPU's matrix units, plus a prompt version that gives every row the same bits.
- [Pinning one library algorithm, so a prompt row does not depend on the prompt's length](../kernels/techniques/projections/pinned-gemm/TECHNIQUE.md): Ask cuBLASLt for its list of algorithms once a matrix shape, keep the first whose sums do not depend on the row count, and use it for every call.

### Kernels: recurrence

- [Kernels for recurrent layers: gated delta, state-space and short convolutions](../kernels/techniques/recurrence/recurrent-scans/TECHNIQUE.md): Run linear-attention and state-space layers fast in both directions: prompts in parallel chunks on the matrix units, and decode over many sequences' states in one launch, with ways to undo rejected drafts.

### Kernels: sampling

- [Sampling kernels: the whole sampling law on the GPU](../kernels/techniques/sampling/token-sampling/TECHNIQUE.md): Apply bias, penalties, temperature, top-k, top-p and min-p to rows of logits, draw a token with a counter-based random number, and verify speculative drafts, without copying logits to the CPU and without sorting the vocabulary.

## Building a kernel's source

Every kernel is source: CUDA files (`.cu`, `.cuh`), Triton files (`.py`), or both. The code is under the Apache License
2.0: keep its notice when you copy it.

- **Triton.** Copy the package folder under the kernel's `torch-ext/`. It compiles when it is first called.
- **CUDA.** Copy the source folder and [the shared headers](../kernels/core/include). The sources also include small
  generated headers: `crit_tuning.h` holds the tile sizes and similar settings, `crit_formats.h` says which weight
  formats to compile, and `registration.h` registers the operations with PyTorch.

The simplest way to get the generated files is to let a checkout of the repository build the kernel once, on a machine
with the target GPU, PyTorch and the CUDA toolkit's `nvcc`. Put the checkout's `kernels`, `cli` and
`inference/core/python` folders on `PYTHONPATH`, then:

```python
from crit_kernels.build import build
folder, package, _ = build("mma-rows")   # archs=["120a"] compiles for that architecture, on a machine without a GPU
```

`folder` then holds the package with its compiled library, the settings that it was built with (`tuning.json`), and the
generated headers in `include/`. Compile the sources in your own build with that folder, the shared headers and the
kernel's folder on the include path. The environment variable `CRIT_KERNEL_CACHE` names the folder that builds go to.

The settings are defaults that work for every shape. The best tile sizes depend on the GPU and the matrix, so time a few
on yours: each page says which settings change only speed and which change the order of a sum.
