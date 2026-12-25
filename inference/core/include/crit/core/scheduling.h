#pragma once
#include "crit/core/model.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace crit::core {
// These identities are logical, never physical allocation or graph-cache keys.
// All callback methods run on the one engine worker and return with their work done, but for a step the model began
// ahead of Core (Model::begun); deadlines cannot preempt a stuck callback. No callback may call this Engine.
struct RequestKey {
    std::uint64_t request = 0, generation = 0;
    std::uint32_t lane = 0;
    bool operator==(const RequestKey&) const = default;
};
// A request's state in the model: Core destroys it after retire(), or without it when the engine fails or closes.
class Session {
public:
    virtual ~Session() = default;
};
struct RequestView {
    RequestKey key;
    std::span<const Token> prompt;
    std::uint32_t output_tokens;
    // Always non-null when supplied by Core; same lifetime as the prompt view.
    const RequestOptions* options = nullptr;
    // A replay after preemption (ModelInfo::replay_exact): the prompt's last `replayed` tokens are the request's own
    // accepted output. Its next token is output position `replayed` (sampling draws, penalties and output history
    // count them), and output_tokens is what remains of its limit.
    std::uint32_t replayed = 0;
};
enum class Admission { ready, deferred, infeasible };
struct WorkItem {
    RequestKey key;
    Session* session;
    WorkBudget budget;
};
struct RowProgress { RequestKey key; Progress progress; };
// An open request as Core counts it (Model::pressure): the tokens its sequence holds, the prompt tokens consumed (a
// replay's included) and the output accepted since it was opened.
struct Occupancy { RequestKey key; Session* session; std::uint32_t tokens; };
struct CommitDecision {
    RequestKey key;
    Session* session;
    std::uint32_t accepted;
    bool terminal, cancelled;
};
// A model Core schedules: requests in generation lanes, stepped in groups on the one engine worker.
class Model {
public:
    virtual ~Model() = default;
    virtual ModelInfo info() const = 0;
    // Return one finite score per target, with the work done. Scoring runs only with all generation sessions
    // retired. Core separately reserves public results.
    virtual std::vector<float> score_request(std::span<const Token>, std::uint32_t first_target, const RequestOptions&);
    // Requires ModelInfo::query_scoring. `target` holds log-probabilities.
    virtual QueryScores score_queries(std::span<const Token>, std::uint32_t first_target, const ScoreQueries&,
                                      const RequestOptions&);
    // Inspection only; no submissions or provisional allocations. Request memory
    // entitlement is extension policy: reserve in open.
    virtual Admission admission(const RequestView&) { return Admission::ready; }
    virtual std::unique_ptr<Session> open(const RequestView&) = 0;
    virtual RowProgress prefill(const WorkItem&) = 0;
    // Exactly one row per compact WorkItem, in any order; variable candidates per
    // row allow ordinary, batched speculative, or solo-specific strategies.
    virtual std::vector<RowProgress> decode(std::span<const WorkItem>) = 0;
    // Optional mixed prefill/decode group. Exactly one progress row per item;
    // all grants are ceilings. One-token grants must make progress. Returned
    // storage and commit obey the same group contract as decode().
    virtual std::vector<RowProgress> execute(std::span<const WorkItem>);
    // All borrowed rows are copied before this call. No output is published until
    // it returns successfully. A throw need not roll back model state: it fails
    // the whole engine, with no publication from this group.
    virtual void commit(std::span<const CommitDecision>) = 0;
    // The request ended with `finish`; its session is destroyed after this returns. Finish::preempted: Core preempted
    // it (replay_exact only) and opens it again later with its accepted tokens replayed (RequestView::replayed).
    virtual void retire(RequestKey, Session&, Finish) = 0;
    // Preemption (replay_exact only), asked between steps with every open session: the bytes the model lacks to run
    // their next step, zero when it has them. While it lacks some, Core preempts a running request and asks again.
    virtual std::uint64_t pressure(std::span<const Occupancy>) { return 0; }
    // The bytes preempting the session would release; zero: Core never preempts it.
    virtual std::uint64_t held(const Session&) { return 0; }
    // For a model that works ahead of Core, given once, before any request. repeats() says, while the model runs a
    // group of decode rows, whether the same rows' next step is the next group as things stand: every open request is
    // one of them, and none has come, been cancelled or stopped meanwhile. The model may then begin that step at once,
    // if every row goes on whatever this group gives it.
    virtual void listen(std::function<bool()> repeats) { (void)repeats; }
    // Whether the model has begun the session's next step. While any session's is begun, Core's next group is those
    // rows; a request that ends or is cancelled before retires as ever, and what its row was given is dropped.
    virtual bool begun(const Session&) const { return false; }
};
}
