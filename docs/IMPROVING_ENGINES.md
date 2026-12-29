# Improving an engine you already have

For an engine whose code you control: your own, or a fork you can change. It stays your engine, with its own server.
You take one technique or kernel at a time from crit's library, measure before and after, and keep what helps. To build
a new engine for a model and a GPU instead, start from [AGENTS.md](../AGENTS.md).

1. [Set up the server and the measurement](#1-set-up)
2. [Measure the engine as it is](#2-measure)
3. [Pick a technique by symptom](#3-pick-a-technique)
4. [Port it](#4-port-it)
5. [Measure again, and keep it only if it helps](#5-measure-again)

## 1. Set up

Install crit ([setup](BUILDING_ENGINES.md#setup)). That is enough to read the library and to measure
a server's speed. Three steps need more: `crit eval probe`, which measures the GPU's own limits, the CUDA toolkit;
`crit eval reference` PyTorch and transformers; and building a kernel PyTorch and the CUDA toolkit. `crit core build` is
for engines built on crit's Core, not for yours.

Your engine needs an OpenAI-compatible server with a streaming `/v1/chat/completions` and `/v1/models`. Start it so that
Eval can measure it:

- **Prompt cache off.** Eval times a full prefill of each prompt. It refuses a server that answers from earlier prompts,
  whether the server reports it or not.
- **The model's own chat template,** with thinking off and no default system prompt, so the server renders the prompts
  the measurement was prepared with.
- **Enough context** for the `--context` you pass, for one request.
- **Token counts in the stream** (`stream_options.include_usage`).

crit Eval's guide has the whole table, with the flags of common servers:
[Setting up the server](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#setting-up-the-server).

## 2. Measure

No crit run is needed. Prepare once per checkpoint, with no engine on the GPU:

```sh
crit eval probe --out device.json
crit eval prepare --model MODEL_DIR --data EVAL_DATA_DIR
crit eval reference --model MODEL_DIR --data EVAL_DATA_DIR
```

`reference` scores the quality texts on the checkpoint itself. It takes the GPU for a while, and only an engine with the
scoring call below has a use for it. Then start your server and measure it:

```sh
crit eval run --url http://127.0.0.1:8000/v1 --model MODEL_DIR --data EVAL_DATA_DIR --device device.json --context TOKENS --out before.json
crit eval status before.json
```

`status` gives each score against its physical limit on your GPU. The goal furthest below its limit is where a
technique can gain most.

**Without the CUDA toolkit,** skip `probe` and leave out `--device device.json` here and in step 5. The scores are
measured the same way and `compare` works, but `status` has no limits to put beside them, so it cannot say how much is
left to gain. If you know your GPU's memory bandwidth, `--bandwidth GBS` gives back the limits that depend on it alone.

**Without quality figures, a faster engine may be a worse one.** Quality is measured through one extra request,
`POST /v1/crit/score`, in which the engine scores fixed texts on the paths it serves with. A server that does not answer
it is measured for speed alone, and `status` begins with `SPEED ONLY`. A change that makes such an engine faster by
damaging its output then looks like a win: rounding too coarsely, a wrong mask, a skipped expert. So add the call to
your engine before you change its arithmetic. crit Eval's guide specifies it and links an example that computes the
answer from your prefill and decode functions:
[The scoring call](https://github.com/crit-labs/crit-eval/blob/main/docs/README.md#the-scoring-call). If your
`/v1/models` card lists `capabilities`, `chat-score-v1` has to be among them.

## 3. Pick a technique

Say what you see, in plain words:

```sh
crit techniques search "slow prompt processing"
crit techniques show quantized-projections
```

[The index](TECHNIQUES.md) lists the same library by symptom. Each page says when the technique helps, when it does not,
what your engine must supply, and what was measured on which GPU. Those numbers hold for that GPU and model, and many
pages say that nothing was measured: yours decides.

Take the technique whose symptom your measurement shows, one at a time. Its share of the time bounds the gain: speeding
up a tenth of a step gains at most a tenth. A profiler trace of one decode step and one prompt gives the shares.

## 4. Port it

Follow the page's section "Port it to your engine", which names the code and the tests to copy.

- Port the host reference and its tests first, and check your device code against them.
- Keep every rule the page lists as one to preserve. Breaking one often changes the output without an error.
- Put the change behind a switch, so the same build can be measured with and without it.
- A kernel template builds for your GPU and loads in any PyTorch engine: `crit kernels build ID` builds it and `crit
  kernels sweep ID` tunes it ([building a kernel's source](TECHNIQUES.md#building-a-kernels-source)).
- Keep the notices of the code you copy ([licensing](LICENSES.md)).

## 5. Measure again

Restart the server with the change on, and nothing else different: same data, context, GPU and server flags.

```sh
crit eval run --url http://127.0.0.1:8000/v1 --model MODEL_DIR --data EVAL_DATA_DIR --device device.json --context TOKENS --out after.json
crit eval compare before.json after.json
crit eval status after.json --baseline before.json
```

Keep the change only when the score it was meant for rises by more than the spread between runs, no other score you
care about falls, and quality stays within the budget. Measure a small gain again on both sides before you believe it.
Otherwise take it out and note what you measured. Then go on with the next technique, with `after.json` as the new
baseline.

`compare` marks a speed-only result. Compare two of those only for the same checkpoint, and read the replies yourself:
nothing else checked them.

## When a full run is worth it

The loop above keeps two result files. A [crit run](RUN_RECORDS.md) also keeps the source, the plan, the checks and the
result of every version, and can switch each option off to show what it adds. It is worth it when you plan several
changes, when the options affect each other, or when someone else has to be able to check the result. Your engine takes
part as an [external engine](RUN_RECORDS.md#external-engines): it is declared with the command that starts its server
and is never rebuilt as crit engine plugins. [AGENTS.md](../AGENTS.md) holds the rules of a run.
