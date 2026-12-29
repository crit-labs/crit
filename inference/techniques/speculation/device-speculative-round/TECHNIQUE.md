# A whole speculative round on the GPU

Draft, verify, accept and update the state in one recorded launch, and let the CPU wait once a round instead of once a
token.

## The problem

A speculative loop driven by the CPU waits for the GPU after each draft and again after verification, then compares
tokens in the host language and launches the next step. When a step takes a few milliseconds, those waits can eat the
gain from drafting. There is a quieter fault too. The verifying pass has K + 1 columns, and kernels that choose their
layout by the number of columns give slightly different logits than a single-token step, so near a tie the text changes.

## When it helps

- Speculative decoding already works and is correct, but a round costs clearly more than an ordinary step.
- A trace shows gaps between kernels in which the GPU waits for the CPU.
- Greedy and sampled requests alike.

## When it does not

- On your engine, verifying K + 1 tokens costs about as much as K + 1 steps. No scheduling repairs that.
- Experts stream from system memory, and each extra column misses its own.
- The loop is not correct yet. Keep the simple version as the reference.

## How it works

The GPU holds each request's pending token, position, remaining allowance and stop tokens. One round, recorded as a CUDA
graph for each width K and batch size:

1. **Draft** K tokens. A drafter with state first takes in the tokens accepted last round. Only the GPU knows how many
   there were, so it always processes a fixed number of columns and hides the surplus by position.
2. **Verify** K + 1 columns, and write the model's prediction for each.
3. **Accept** the drafts that match, add the correction or bonus token, respect stops and the allowance.
4. **Commit**: move the position, and keep the state after the last accepted column.
5. **Pack** counts and tokens into one small block copied to pinned memory. The CPU waits for that alone.

**Truncation.** If the CPU keeps fewer tokens, for instance after a stop string, the commit is run again with a smaller
count. It must therefore start from the round's saved start.

**Same bits at every width.** For each kernel in the step and the verifying pass, fix how a sum is split and combined by
the matrix, never by the number of columns.

**Finite padding.** Unused columns are masked, but a mask multiplies by 0, and 0 times NaN is NaN. Start buffers at
zero, and give unused columns a valid token and position.

**Is it worth it?** Compare the round's time with an ordinary step's. If a round costs more than about 1.3 steps, look
for overhead (waits, small launches) before tuning kernels. Then choose the K with the most tokens per second, on prose,
code and several languages. Recording several widths and choosing by recent acceptance adapts to the text.

**Copied drafts** can override a neural drafter where a [repeated passage](../mtp-decode/TECHNIQUE.md) is long.

## Port it to your engine

The engine supplies three steps that can be recorded, with fixed addresses, no waiting and no allocation: draft, verify,
and a commit that reads the accepted count from GPU memory.

Preserve:

- the acceptance rule of the simple loop;
- one readback a round;
- a commit that can be repeated with a smaller count;
- draws tied to the output position, for [sampling](../../sampling/token-sampling/TECHNIQUE.md);
- [recurrent state](../../recurrence/recurrent-state-recovery/TECHNIQUE.md) returned to the accepted token as well.

Reference: [rounds.py](../../../core/python/crit_plugins/rounds.py) (a complete round driver in torch),
[python_round.py](code/python_round.py) (sampled predictions, copied drafts), [catch_up.py](code/catch_up.py) (drafters
with state), [column_invariance.py](code/column_invariance.py) (a check for any batched operator),
[round_budget.py](code/round_budget.py); tests: [test_python_rounds.py](../../../../tests/test_python_rounds.py),
[test_device_rounds.py](../../../../tests/test_device_rounds.py). The first test for a port: greedy text with drafts
equals greedy text without, at every width.

## What was measured

No speed is claimed. The tests show that rounds recorded as CUDA graphs emit the same tokens as unrecorded ones and as
plain greedy decoding of a small artificial model.

## Sources

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192): speculative decoding.
- [CUDA Programming Guide: CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html):
  recording a round and launching it at once.
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/):
  why a kernel's result may depend on the batch size.
- crit's own work: the round, its repeatable commit and the check of a round's cost.
