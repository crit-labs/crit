#pragma once
// Step engines: a Model whose model code lives behind C callbacks, for engines written in another language
// (crit_core.native.StepEngine drives one from Python through ctypes). Core's runtime keeps everything else: the
// scheduler with mixed prefill/decode batches, admission, request options, stop tokens, cancellation, retirement and
// the scoring barrier. The engine implements a step: given one row per scheduled request, it computes them together
// and reports each row's progress and tokens. The callbacks run on the engine's one worker thread, never at once.
//
// Shared library: Core builds crit_core_steps, which exports the native engine ABI (crit/native_engine.h) plus
//   void* crit_engine_open_steps(const char* configuration_json, const crit::core::StepCallbacks* callbacks)
//   void* crit_engine_open_steps_rounds(const char* configuration_json, const crit::core::StepCallbacks* callbacks,
//                                       const crit::core::StepRounds* rounds)
// returning an engine handle the other crit_engine_* functions take. The callbacks and their user pointer must stay
// valid until crit_engine_close returns.
#include <crit/native_engine.h>
#include <cstdint>
#include <string_view>

namespace crit::core {
// The structures are standard layout with fixed-width fields, so other languages can mirror them.
// One request: its key, prompt and output limit, and its options as a JSON object: the sampling fields it set
// ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty", "frequency_penalty", "presence_penalty",
// "logit_bias" as {"id": bias}, a banned token's bias as -Infinity (Python's json spelling), "min_tokens",
// "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n", "dry_breakers" as token ids),
// "stop_tokens" (the effective list), "logprobs" (alternatives per token),
// "replayed" (a replay after preemption: the prompt's last tokens that are its own accepted output,
// RequestView::replayed), "replay" (a forced continuation, ReplayContinuation), "plain" (decode without drafting, PlainDecoding, and every
// constrained request), "decode_via_prompt" (true: the engine computes each decode row as a one-token prompt chunk,
// RequestOptions::decode_via_prompt; never in a native round) and "attachment" (the id of host-side state for the
// request, HostAttachment) with
// "constrained" (every token masked by Core's host side; one token per row, in a native round only where the rounds
// mask, StepRounds::masks).
struct StepRequest {
    std::uint64_t request = 0, generation = 0;
    std::uint32_t lane = 0, prompt_tokens = 0;
    const std::int32_t* prompt = nullptr;
    std::uint32_t output_tokens = 0, reserved = 0;
    const char* options_json = nullptr;
};
// One scheduled row: the session the engine's open returned and the row's WorkBudget.
struct StepRow {
    std::uint64_t session = 0;
    std::uint32_t prefill_tokens = 0, output_tokens = 0, token_work = 0;
    std::int32_t prefill_complete = 0;
};
// What the engine reports per row (Core's Progress): prompt tokens consumed this step (reused ones included), the
// reused prefix, the token work actually computed (mixed batches; zero takes the prompt tokens computed, or one per
// token), the tokens produced, whether prefill is complete, for a decode row the drafts its round verified plus
// one (0: not reported), and the prompt tokens the row holds in a prefill pass after the step (Progress::pass_tokens:
// an engine that declares "prefill_pass_tokens" and "prefill_pass_steps" may work on a span of the prompt over
// several steps and report its tokens consumed in the step that ends the pass; one that declares "decode_pass_steps"
// may report no token for a decode row over that many steps in a row, and the tokens those passes computed together in
// the step that ends them). The tokens go to tokens[row * max_row_tokens ...]; with token log-probabilities, each token's
// into logprobs[row * max_row_tokens + i] and its alternatives into top_ids/top_logprobs[(row * max_row_tokens + i) *
// max_top_logprobs ...], ranked as Core's TokenLogprob rows are.
struct StepProgress {
    std::uint32_t prompt_tokens = 0, reused_prompt_tokens = 0, token_work = 0, tokens = 0;
    std::int32_t prefill_complete = 0, drafted = 0;
    std::uint32_t pass_tokens = 0;
};
// Core's CommitDecision for one row of the last step: the tokens Core kept (stops and the output limit trim them),
// whether the request ends or was cancelled (or failed). Every step Core ran is kept, or its request ends and retire()
// drops the sequence. A model need not undo a step (a replayed prompt chunk's state written in place,
// crit_plugins.prompt_graphs).
struct StepDecision {
    std::uint64_t session = 0;
    std::uint32_t accepted = 0;
    std::int32_t terminal = 0, cancelled = 0;
};
// An open session as Core counts it (Model::pressure's Occupancy): the tokens its sequence holds.
struct StepOccupancy {
    std::uint64_t session = 0;
    std::uint32_t tokens = 0, reserved = 0;
};
// Native decode rounds (optional: step_engine's `rounds`, crit_engine_open_steps_rounds). A decode step whose rows' sessions all sit in the round's
// slots runs without the step callback: Core launches the engine's round for those slots (a captured device graph
// that drafts, verifies, accepts and copies its result block to host memory), waits for the block and reports each
// row's tokens, so nothing in the engine's language runs while its requests decode. The engine keeps its decoding rows
// packed in slots 0 .. rows - 1 and names their sessions in slot_session (0 for a slot Core must not run natively);
// every other step (prompt chunks, a row outside the slots, a constrained request where the rounds do not mask, a
// request asking for more alternatives than the rounds rank) goes to `step` as before. After a native round Core
// calls `commit` only when a decision trims, ends or cancels a row or the round ran a constrained row, with last =
// {rows, width, 1} naming that round (last[2] is 0 after a `step`).
struct StepRounds {
    void* user = nullptr;
    // Launches the round of slots 0 .. rows - 1 at `width` drafts; returns without waiting. 0 on success. Each round
    // has two forms: `logprobs` 1 launches its log-probability form, which writes the log-probability buffers below
    // with its block and runs the rows that follow a continuation of their own (a replay's), 0 its plain form, which
    // does neither and costs less. Core launches the log-probability form when a row's request asks for
    // log-probabilities or replays a continuation, else the plain one.
    int (*launch)(void* user, std::uint32_t rows, std::uint32_t width, std::uint32_t logprobs) = nullptr;
    // Returns once the launched round's block is in host memory. 0 on success.
    int (*wait)(void* user) = nullptr;
    // The result block: max_rows rows of row_stride entries of entry_bytes (4 or 8) each, per slot: [0] tokens
    // emitted, [1] drafts matched, [2] frontier after the round, [3 ..] the emitted tokens and, from entry
    // `telemetry` (0: none; past the widest round's tokens), the row's words: its drafts accepted, then `counters`
    // counters of the engine's own, which the configuration's round_counters name.
    const void* block = nullptr;
    std::uint32_t row_stride = 0, entry_bytes = 8, max_rows = 0, telemetry = 0;
    // widest: the widest round the engine runs (open checks its settings hold it for every row count given a width).
    std::uint32_t counters = 0, widest = 0;
    // The round's width for r rows at widths[r - 1], read before each round; a negative entry runs r rows through
    // `step`. The engine may change the entries between steps (a draft-width policy: each round's own copy of the
    // next round's widths into this array among them), each within `widest`; a row count negative at open stays so.
    const std::int32_t* widths = nullptr;
    // [max_rows]: each slot's session handle (0: empty), written by the engine between steps.
    const std::uint64_t* slot_session = nullptr;
    // [3], written by Core: rows and width of the last step's round, and 1 when it ran natively.
    std::uint32_t* last = nullptr;
    // Optional [4], written by Core: native rounds run, the rows they ran, how many of those rounds ran the
    // log-probability form and how many Core launched ahead (`ahead`).
    std::uint64_t* runs = nullptr;
    // Optional, written by each log-probability round with its block (null: a request asking for log-probabilities
    // decodes through `step`): each slot's log-probability of the round's emitted tokens, [max_rows][widest + 1]
    // floats, and `top` ranked alternatives of each, top_ids [max_rows][widest + 1][top] (int64) and top_logprobs
    // (floats), ranked as Core's TokenLogprob rows are. Core gives a request asking for log-probabilities its row's (a
    // request asking for more than `top` alternatives decodes through `step`).
    const float* logprobs = nullptr;
    const std::int64_t* top_ids = nullptr;
    const float* top_logprobs = nullptr;
    std::uint32_t top = 0;
    // Optional, written by the engine from any thread: while the word is nonzero a decode step goes to `step` although
    // a round could run it, so the engine's own code runs between two rounds (to hand device memory another program
    // took back, say). The engine clears the word in that step.
    const std::uint32_t* boundary = nullptr;
    // 1: the rounds mask a constrained request's row by the allowed set the engine staged for its slot, and cut its
    // drafts, so it emits one token a round from that set. Core then runs constrained requests in native rounds and
    // calls `commit` after every round that ran one: the engine checks the token against the set, advances the
    // request's matcher and stages the slot's next set there, before Core launches the next round. 0: a constrained
    // request decodes through `step`.
    std::uint32_t masks = 0;
    // Optional packed rounds (ragged verify: each round verifies only the columns its rows draft, captured per total).
    // buckets[r - 1], read with widths[r - 1] before each round of r rows, is the packed round Core launches through
    // launch_packed (an index below max_buckets that the engine's own table resolves), -1 the rectangular round through
    // `launch`; the engine rewrites it between steps as it does widths. Null buckets or launch_packed: every round
    // through `launch`. Core counts a packed round's token work as the rectangular round's (its width + 1 a row).
    const std::int32_t* buckets = nullptr;
    std::uint32_t max_buckets = 0;
    int (*launch_packed)(void* user, std::uint32_t rows, std::uint32_t width, std::uint32_t logprobs,
                         std::uint32_t bucket) = nullptr;
    // Optional: the rounds number their results (null: Core takes a round's after `wait`). The results lie in two
    // halves of host memory: the block and the log-probability buffers above are the first half's, and the second's lie
    // half_bytes past them. A round writes its results into the half its number's parity names, and then its number,
    // one more than the round's before (whoever launched that one), into the first of the half's own three words:
    // number[0] in the first half. Core waits for the number, so it reads a round's results while the next round runs.
    // The other two words are the round's times on the device's clock, in ns: how long the device stood still between
    // the round before it and this one, and how long this one ran (0: not timed). running(user) says whether the
    // rounds' stream has work left: 1 it has, 0 none, negative on a failure; Core asks while a number is overdue.
    const std::uint64_t* number = nullptr;
    std::uint64_t half_bytes = 0;
    int (*running)(void* user) = nullptr;
    // 1, for rounds that number their results: Core may launch the same rows' next round before the one it waits for
    // ends, so that the device goes from one to the other. It does where the rows go on whatever the round gives them
    // (each has more output left than the round has columns; one that meets a stop token has a round run for nothing,
    // so the device has first stood still between each row's rounds for as long as one runs) and nothing else waits for
    // the engine, at the widths as the engine wrote them last; never a packed round, rounds that are not timed, after a
    // round with a constrained row, or with replay_exact. Every callback still runs with the device idle, the rows then
    // up to one round past the tokens Core gave them: that round's are Core's next step. `commit` follows a native
    // round only when it ran a constrained row: of a row that ends the engine hears by `retire`.
    std::uint32_t ahead = 0;
};

// Every callback but release returns 0 on success; any other value fails the engine, with error()'s message. Optional
// callbacks may be null.
struct StepCallbacks {
    void* user = nullptr;
    // Optional (null: always ready): 0 ready, 1 deferred, 2 infeasible (the request fails alone). Inspection only.
    int (*admission)(void* user, const StepRequest*) = nullptr;
    // A new session for the request; *session is the engine's handle for it in every later call.
    int (*open)(void* user, const StepRequest*, std::uint64_t* session) = nullptr;
    // One step over `count` rows (one per scheduled request, in any order). Buffers are sized from the configuration's
    // max_row_tokens and max_top_logprobs; the logprob buffers are null without token_logprobs.
    int (*step)(void* user, const StepRow* rows, std::uint32_t count, StepProgress* progress, std::int32_t* tokens,
                float* logprobs, std::int32_t* top_ids, float* top_logprobs) = nullptr;
    // Optional: Core's decisions for every row of the last step, before it publishes their tokens.
    int (*commit)(void* user, const StepDecision* decisions, std::uint32_t count) = nullptr;
    // Optional: the request ended (Finish as int: 0 length, 1 stop, 2 cancelled, 3 failed, 4 preempted: it is opened
    // again later, its accepted tokens replayed, "replayed" in its options) and its session retires.
    int (*retire)(void* user, std::uint64_t session, int finish) = nullptr;
    // Optional: the session is destroyed; the engine drops it. Must not fail.
    void (*release)(void* user, std::uint64_t session) = nullptr;
    // Optional scoring (configuration "scoring": true): native_api::score's arguments and buffers for one sequence.
    int (*score)(void* user, const std::int32_t* ids, std::uint32_t count, std::uint32_t first_target, const char* path,
                 const std::int32_t* queries, std::uint32_t per_target, std::uint32_t top_k, float* target, float* query,
                 std::int32_t* argmax, std::int32_t* has_argmax, std::int32_t* top_ids, float* top_logprobs) = nullptr;
    // The last failure's message into out (at most capacity bytes with the terminating zero); returns its length.
    int (*error)(void* user, char* out, int capacity) = nullptr;
    // Optional: the facts of a request whose session retires with a result (length or stop), before `retire`: given
    // Core's own (core_facts, a JSON object of its decode rounds, with `_native`, each round's kind), the JSON object
    // the request's result carries, written into out (at most capacity bytes with the terminating zero); returns its
    // length (capacity or more: called again with room for it, when it writes what it wrote the first time), negative
    // to keep Core's facts alone.
    int (*facts)(void* user, std::uint64_t session, const char* core_facts, char* out, int capacity) = nullptr;
    // With "replay_exact" (preemption by replay, ModelInfo::replay_exact), required: Model::pressure, the bytes the
    // engine lacks for the next step of its `count` open sessions, and Model::held, the bytes preempting a session
    // releases.
    int (*pressure)(void* user, const StepOccupancy* open, std::uint32_t count, std::uint64_t* bytes) = nullptr;
    int (*held)(void* user, std::uint64_t session, std::uint64_t* bytes) = nullptr;
};

// StepRounds launchers over captured CUDA graphs, exported by crit_core_steps (the CUDA driver API is loaded at run
// time, libcuda.so.1 or nvcuda.dll, so Core builds without a CUDA toolkit):
//   void* crit_rounds_cuda_open(uint64_t stream, const uint64_t* graphs, const uint64_t* logprob_graphs,
//                               uint32_t max_rows, uint32_t max_width)
//   int crit_rounds_cuda_launch(void* user, uint32_t rows, uint32_t width, uint32_t logprobs)   // a StepRounds::launch
//   int crit_rounds_cuda_packed(void* user, uint32_t max_buckets, const uint64_t* graphs, const uint64_t* logprob_graphs)
//   int crit_rounds_cuda_launch_packed(void* user, uint32_t rows, uint32_t width, uint32_t logprobs, uint32_t bucket)
//                                                                            // a StepRounds::launch_packed
//   int crit_rounds_cuda_wait(void* user)                                    // a StepRounds::wait
//   int crit_rounds_cuda_running(void* user)                                 // a StepRounds::running
//   void crit_rounds_cuda_close(void* user)
//   int crit_rounds_cuda_error(char* out, int capacity)                      // the last failure's message
// graphs[(rows - 1) * (max_width + 1) + width] is a plain round's CUgraphExec (0: none), logprob_graphs the same table
// of the log-probability rounds (null: none; an engine whose rounds have one form gives its graphs twice), and stream a
// CUstream, as a framework reports them (torch.cuda.CUDAGraph's raw_cuda_graph_exec(), torch.cuda.Stream's
// cuda_stream). launch replays the form's graph on the stream; wait synchronizes the stream, running queries it. open
// returns null when the driver or a symbol is missing. crit_rounds_cuda_packed registers packed rounds (ragged verify):
// graphs[((rows - 1) * (max_width + 1) + width) * max_buckets + bucket] (0: none), logprob_graphs the same (null:
// none); launch_packed replays one.

// A NativeEngine (concurrent_requests set) around a step model. The configuration JSON holds "engine", Core's
// settings: "implementation", "vocabulary" and "context" (required), "valid_vocabulary", "prefill_chunk" (default
// min(512, context)), "stop_tokens", "max_concurrency" (default 8), "max_pending" (default max_concurrency),
// "pending_timeout_ms" (how long a request may wait for a lane, default 30000),
// "max_batch_tokens" (mixed batches; default prefill_chunk + max_concurrency * max_row_tokens, 0 separates prefill and
// decode steps), "batch_policy" ("fair" or "decode_first"), "max_row_tokens" (most tokens one row reports, default 1),
// "decode_token_work" (default 1), "prefill_work_quantum" (default 1: prompt work granted in its multiples, so the
// prefill chunk as the quantum keeps a prompt's chunk boundaries whatever shares its steps), "sampling" (the fields the
// engine applies, as ModelInfo::sampling), "token_logprobs" and "max_top_logprobs", "scoring" and "score_paths",
// "host_limit" (bytes, default 1 GiB), "replay_exact" (ModelInfo::replay_exact: Core may preempt a running request
// and replay it, through the pressure and held callbacks), "round_counters" (the names of the counters a native round's words carry); and
// "facts", a JSON object merged into crit_engine_info. invalid_argument for a missing or invalid setting, a missing open
// or step callback, and native rounds the settings cannot hold (a width's columns past max_row_tokens,
// decode_token_work or, with mixed batches, max_batch_tokens; words inside the widest round's tokens; counters other
// than round_counters names). `rounds` (optional, valid until crit_engine_close returns) runs decode steps natively
// (StepRounds).
//
// Each generation that ends with a result carries the facts of its decode rounds (StepCallbacks::facts adds the
// engine's): "rounds" (decode rows after prefill, one target pass each), and when it drafted "accepted" (per round: a
// native round's word, else the row's tokens less one) and "drafted" (per round: a native round's width, else what the
// engine reported in StepProgress::drafted; only when every round's is known), and each of round_counters summed over
// its native rounds' words when it ran one.
NativeEngine step_engine(std::string_view configuration_json, const StepCallbacks&, const StepRounds* rounds = nullptr);
}
