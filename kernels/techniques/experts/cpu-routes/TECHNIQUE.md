# Joining CPU work inside a GPU stream

Two small kernels hand a layer's CPU share to host threads and collect the answer, inside the GPU's own stream, so that
a recorded CUDA graph can contain the exchange.

## The problem

When the CPU computes some of a layer's experts, the usual exchange stops the GPU: wait for the stream, copy the routes
to the host, compute, copy back, launch again. That happens in every layer of every step, and it rules out CUDA graphs,
since the host has to look at the routes in the middle.

## When it helps

- The CPU serves [expert misses](../../../../inference/techniques/experts/expert-offload/TECHNIQUE.md) during decode.
- Decode steps are recorded as CUDA graphs.

## When it does not

- Every miss goes over the link, or every expert is on the GPU.
- Prompts: a chunk routes to so many experts that staging them over the link is the better way.

## How it works

1. **Post.** One block of 256 threads walks the layer's routes in order and lists those whose expert is marked "on the
   CPU": the experts, the tokens in order of first use, and those tokens' input rows. It writes them into a job in
   pinned host memory, issues a system-wide fence, and then raises the job's ready word. If there is nothing for the
   CPU, it writes the answer itself, so the wait costs nothing.
2. **The GPU keeps working** on the experts it holds, while host threads that poll the ready word compute the job.
3. **Join.** The stream waits on the job's done word, in the stream and not on the host.
4. **Scatter.** One block a route copies the CPU's row into the layer's array of route rows. The usual pass then sums
   each token's rows in the router's order, as if the GPU had computed them all.

If the CPU failed, scatter writes NaN rows and a status word. A sum with a part missing would look valid.

## Port it to your engine

The engine supplies:

- pinned host memory for the jobs, with a ready word, a done word and a payload;
- host threads that poll for jobs and are awake before the stream arrives;
- a wait in the stream on a memory word;
- a CPU implementation that returns one row a route, with
  [the GPU's bits](../../../../inference/techniques/experts/host-expert-arithmetic/TECHNIQUE.md).

Preserve:

- payload first, then the fence, then the ready word;
- inputs rounded to the precision the GPU's kernel reads, so both quantize the same values;
- one post and one join a layer: the next layer needs this layer's sum;
- the failure path.

Reference: [routes_cuda](routes_cuda) (the two kernels),
[handoff_device.cuh](../../../../inference/core/python/crit_plugins/host/handoff_device.cuh) (the job's words as the GPU
sees them), [host_tier.h](../../../../inference/techniques/experts/expert-offload/code/host_tier.h) (the payload's
layout), [test_cpu_routes.py](tests/test_cpu_routes.py). How to build the sources:
[the index](../../../../docs/TECHNIQUES.md#building-a-kernels-source).

## What was measured

RTX 5090 and a Ryzen 5 9600 under WSL2: a layer without CPU work pays about 5 us for its post and join. In a decode
layer of Qwen3.8-Flash-Next with one missed expert, the handoff took 36 us of 145, and computing the expert the other
109. The kernels have not been timed on their own.

## Sources

- [Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models](https://arxiv.org/abs/2402.07033):
  computing missed experts on the CPU.
- crit's own work: the exchange inside the stream.
