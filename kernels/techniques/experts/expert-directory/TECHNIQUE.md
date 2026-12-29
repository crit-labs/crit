# An expert cache that plans and fills itself on the GPU

One kernel looks up a layer's routed experts, decides which to admit and evict, and lists the copies; a second kernel
makes them. The host is never asked.

## The problem

A [cache of experts](../../../../inference/techniques/experts/expert-offload/TECHNIQUE.md) has to answer, in every layer
of every step: which of these experts are here, and where do the missing ones go? If the host answers, the GPU stops in
every layer to send its routes over, and the step cannot be recorded as a CUDA graph.

## When it helps

- Experts are cached in GPU memory and misses are copied from host memory.
- Steps are recorded as CUDA graphs, or per-layer synchronization shows up in a profile.

## When it does not

- All experts are resident: nothing needs planning.
- Whole prompt chunks, which need nearly every expert. Stage those with the copy engine, a layer ahead.
- As a faster copy: the link sets the speed, not the kernel (see the measurements).

## How it works

**The plan** is one block of 256 threads for each layer.

- The distinct routed experts are listed in route order.
- Hits are pinned, so that nothing in this step evicts them.
- Misses are decided in the same order. Each takes the next place that is neither pinned nor used recently: a clock hand
  found by a warp scanning windows of 32 places, or a list of the experts routed longest ago that was made once at the
  start of the step.
- The output is a table from expert to place, a list of copies, and counters.

**The fill** copies each listed expert from pinned host memory, read directly at its GPU address, into its place. Every
launch has a fixed size, and blocks without a copy exit. There is no allocation and no synchronization, so a graph
replays both kernels.

**With a file behind host memory**, the plan's copies are posted to the host as a job. The host answers each with a row
of host memory, reading the file where needed, and the GPU then swaps: the missed expert goes up, the evicted one comes
down.

## Port it to your engine

The engine supplies:

- the cache as one tensor of equal places, and host memory registered with CUDA so that a kernel can read it;
- the directory's arrays: place of an expert, expert in a place, last use, pins and counters;
- the routed ids of each layer.

Preserve:

- decisions in route order, from the routing history alone, so that a run repeats;
- pinned hits, and copies ordered before the kernel that reads them;
- a host version of the same rule to test against, plan for plan.

Reference: [directory_cuda](directory_cuda) (plan, fill and exchange),
[device_cache.py](../../../../inference/techniques/experts/expert-offload/code/device_cache.py) (the rule on the host),
[device_directory.py](../../../../inference/techniques/experts/expert-offload/code/device_directory.py) (the arrays, and
the rule in tensor operations), [test_expert_directory.py](tests/test_expert_directory.py),
[test_cache.py](../../../../inference/techniques/experts/expert-offload/tests/test_cache.py). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090 over PCIe, random blocks of 2.76 MB from registered host memory, inside a CUDA graph:

| Experts a call | Fill kernel (128 blocks) | One copy-engine call an expert | From GPU memory |
| --- | --- | --- | --- |
| 1 | 107 us (25.8 GB/s) | 149 us | 7.3 us |
| 4 | 416 us (26.6 GB/s) | 473 us | 21.0 us |
| 16 | 1,655 us (26.7 GB/s) | 1,637 us | 76.4 us |

- The fill runs at the link's speed. Grid size and load width change nothing from 4 blocks up.
- Few blocks are enough, and they leave the GPU to other work. Beside a memory-bound product that takes 525 us alone, a
  fill of 4 blocks slowed it to 534 us and one of 128 blocks to 764.
- The plan has not been timed on its own.

## Sources

- [MoE-Infinity: Efficient MoE Inference on Personal Machines with Sparsity-Aware Expert Cache](https://arxiv.org/abs/2401.14361):
  an expert cache in GPU memory.
- crit's own work: planning and filling the cache without the host.
