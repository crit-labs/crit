# Running a dense model that is larger than the GPU

Give each layer one of three places (GPU, streamed from host memory, or computed on the CPU), predict the step time of
each plan from bandwidths measured on the machine, and keep the plan that measures fastest.

## The problem

A dense model reads every weight for every token, so weights that do not fit the GPU must either cross the PCIe link or
be computed where they lie. Which is faster depends on the machine: a CPU with fast memory can read its weights quicker
than the link can deliver them. A fixed "N layers on the GPU" setting does not know that.

## When it helps

- A dense model's weights plus KV cache exceed the GPU's memory but fit host memory.
- One sequence, or a few rows, decode per step.

## When it does not

- The weights fit: keep them on the GPU.
- The model is a mixture of experts: only the routed experts are read per token, so place
  [experts](../../experts/expert-offload/TECHNIQUE.md) instead of layers.
- A quantized form that fits meets your quality needs. It is usually far faster than any offload.

## How it works

Three places for a layer, as one unit with its weights in one contiguous range:

- **Resident**: weights stay on the GPU. Time: `bytes / device_bandwidth`.
- **Streamed**: weights are uploaded every step from pinned memory into one of two staging buffers. The upload of
  streamed layer `k + 2` waits until layer `k` has released its buffer and then overlaps the layers in between. Time:
  `max(bytes / device_bandwidth, bytes / upload_bandwidth)`.
- **Host**: the CPU computes the layer, with its KV cache in host memory. Time: `bytes / host_bandwidth`, plus one round
  trip of the activations per run of consecutive host layers.

The planner makes up to three plans: all resident if that fits, the overflow on the host, and the overflow streamed
(with two buffers of the largest streamed layer taken from the budget). Resident layers are chosen by time saved per
byte. It returns the plans sorted by predicted time. Time those near the front for a few real steps and keep the
measured winner: a wrong bandwidth can then reorder the candidates, but never makes you keep a plan that measured
slower.

## Port it to your engine

Your engine supplies the bytes per layer, the memory budget, four measured numbers (device, upload and host bandwidth in
GB/s, and the nanoseconds of an activation round trip) and the code that runs a plan: fast CPU matrix-vector products, a
copy stream with events, pinned memory.

Preserve:

- a streamed layer is read only after its upload's event, and its buffer is refilled only after the layer released it;
- the CPU reads activations after their copy down has completed, the GPU after the copy back;
- a layer's KV cache lives where the layer runs, so changing a layer's place starts a new sequence or moves its cache;
- plans are ranked by prediction and chosen by measurement.

Reference: [planner.py](code/planner.py), pure Python with no imports; `candidates(sizes, budget, rates)` is the whole
interface. Its cases are in [test_reusable_techniques.py](../../../../tests/test_reusable_techniques.py). The code that
runs a plan is not supplied.

## What was measured

One machine: RTX 5090, 12 host threads with AVX-512, a synthetic model of 16 layers of 436 MB (7 GB of BF16 weights),
the GPU budget set to part of the weights, another process using the CPU meanwhile. Measured rates: device 1,131 GB/s,
upload 28.8 GB/s, CPU products 35 GB/s, activation round trip 21 us.

| Weights on the GPU | Plan | Predicted ms per step | Measured |
| --- | --- | ---: | ---: |
| 25% | 12 layers on the host | 147 | 171 |
| 25% | 14 layers streamed | 214 | 212 |
| 60% | overflow on the host | 91 | 94 |
| 60% | overflow streamed | 139 | 137 |

The host won both times here because its memory is faster than the link. On another machine it may not.

## Sources

- [FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU](https://arxiv.org/abs/2303.06865):
  choosing by a cost model what lies on the GPU, in host memory and on disk.
- crit's own work: the three places for each layer and the planner here.
