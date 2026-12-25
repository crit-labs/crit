#pragma once
#include "crit/core.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

// The runtime's request record and the request rules its files share (defined in progress.cpp).
namespace crit::core::detail {
struct RequestWakeup {
    std::mutex mutex;
    std::condition_variable cv;
    bool changed=false;
    void notify() {
        { std::lock_guard lock(mutex); changed=true; }
        cv.notify_one();
    }
};
using Clock = std::chrono::steady_clock;
// Worker-private phase observations; folded into Result::timing at completion.
struct PhaseClock {
    Clock::time_point admitted, prefilled, first, last;
    bool has_admitted = false, has_prefilled = false, has_first = false;
    std::uint32_t prefill_tokens = 0, reused_tokens = 0, decode_steps = 0, preemptions = 0;
    // The counts when its latest replay began: a replay prefills its prompt anew, and may reuse a prefix of it again.
    std::uint32_t replay_prefill = 0, replay_reused = 0;
    // Admission is the first one: a replay keeps the request's queue time, prefill and first token as they were.
    void admit() { if(!has_admitted) { admitted = Clock::now(); has_admitted = true; } }
    void preempt() { ++preemptions; replay_prefill = prefill_tokens; replay_reused = reused_tokens; }
    // Reuse is valid only for a prompt prefix: before any computed prompt token (of the latest replay's prompt).
    bool reuse_allowed() const { return prefill_tokens - replay_prefill == reused_tokens - replay_reused; }
    // One accepted step: prompt tokens consumed (of which reused), whether prefill
    // had already completed before the step, whether it completes now, tokens published.
    void step(std::uint32_t prompt_tokens, std::uint32_t reused, bool was_prefilled, bool prefilled_now, std::size_t published) {
        const auto now = Clock::now();
        prefill_tokens += prompt_tokens;
        reused_tokens += reused;
        if(was_prefilled) ++decode_steps;
        if(!was_prefilled && prefilled_now && !has_prefilled) { prefilled = now; has_prefilled = true; }
        if(published) { if(!has_first) { first = now; has_first = true; } last = now; }
    }
};
inline std::uint64_t elapsed_ns(Clock::time_point from, Clock::time_point to) {
    return to > from ? std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count()) : 0;
}
struct Request {
    std::uint64_t id = 0;
    std::chrono::steady_clock::time_point submitted;
    PhaseClock phases;
    Reservation storage, staging_storage;
    // With ModelInfo::replay_exact the prompt holds room for the output: a preempted request's accepted tokens follow
    // its own prompt_tokens there, the last `replayed` of the prompt its replay prefills (RequestView::replayed).
    std::vector<Token> prompt;
    std::uint32_t prompt_tokens = 0, replayed = 0;
    RequestOptions options;
    std::uint32_t output = 0, first_target = 0;
    bool scoring = false;
    std::vector<Token> staging;
    std::vector<float> score_output;
    ScoreQueries queries;
    bool has_queries = false;
    QueryScores query_output;
    std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false);
    std::mutex mutex;
    std::condition_variable cv;
    Result result;
    std::exception_ptr error;
    bool done = false;
    // Whether the waiter takes each token as it is published (a streaming sink), under the lock: a waiter that takes
    // its tokens at completion is woken only then.
    bool streaming = true;
    Request() = default;
    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    ~Request() { release(); }
    // Frees every host owner charged to this request, then returns its charges; idempotent. Needs exclusive access:
    // the submitting thread before publication, the consumer once done is set (completion is the worker's last
    // access to these owners), or the last owner.
    void release() noexcept {
        std::vector<Token>().swap(prompt);
        options = {};
        std::vector<Token>().swap(staging);
        std::vector<float>().swap(score_output);
        queries = {};
        query_output = {};
        result = {};
        // The ledger last: memory is freed before its charge becomes available again.
        staging_storage = {};
        storage = {};
    }
};
inline std::uint32_t valid_vocabulary(const ModelInfo& info) {
    return info.valid_vocabulary ? info.valid_vocabulary : info.vocabulary;
}
// Valid-vocabulary checks pass a message that names the valid vocabulary.
void validate_tokens(std::span<const Token> tokens, std::uint32_t vocabulary,
                     const char* message = "token outside declared vocabulary");
// The pass a row holds before a step (ModelInfo's prefill_pass_tokens and decode_pass_steps): its prompt tokens past
// the frontier, and the steps in a row that consumed no prompt token and produced none.
struct Pass { std::uint32_t tokens = 0, steps = 0; };
// The contract of one row's progress.
// This only validates: frontier changes, mixed work accounting and publication stay with the caller.
void validate_progress(const Progress& p, const WorkBudget& budget, std::uint32_t frontier,
                       const Request& request, const ModelInfo& info, Pass pass, const char* message);
inline bool has_sampling(const SamplingOptions& s) {
    return s.temperature || s.top_p || s.top_k || s.seed || s.min_p || s.repetition_penalty || s.frequency_penalty ||
           s.presence_penalty || !s.logit_bias.empty() || s.min_tokens || s.dry_multiplier || s.dry_base ||
           s.dry_allowed_length || s.dry_penalty_last_n || !s.dry_breakers.empty();
}
inline bool has_generation_options(const RequestOptions& o) {
    return has_sampling(o.sampling) || o.stop_tokens || o.logprobs || o.priority;
}
// Generation log-probabilities: a value never NaN or +inf and at most zero within the tolerance (-inf is a
// zero probability). Ranked rows of `width` alternatives hold distinct valid ids in non-increasing order.
bool logprob_value(float x);
void validate_ranked(std::span<const TokenLogprob> rows, std::size_t width, std::uint32_t valid);
// The requested rows of one step's tokens (Progress::tokens). Counts are exact.
struct LogprobRows { std::span<const float> chosen; std::span<const TokenLogprob> top; std::size_t width = 0; };
LogprobRows logprob_rows(const RequestOptions& options, const Progress& progress, std::uint32_t valid);
struct Decision { std::uint32_t accepted = 0; Finish finish = Finish::length; bool terminal = false; };
// The trim rule: stop tokens (kept), then the output budget.
Decision decide(std::span<const Token> tokens, std::span<const Token> stops, std::uint32_t remaining);
// Result extents before staging one step, restored when its commit fails.
struct Extents { std::size_t tokens = 0, logprobs = 0, top = 0; };
Extents extents(const Result& r);
void restore(Result& r, const Extents& e);
// Appends one step's accepted logprob rows, copied before commit can invalidate borrowed rows. Lock held.
void stage_output(Request& r, const LogprobRows& rows, std::uint32_t accepted);
}
