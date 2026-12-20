// Preemption by replay (core/src/runtime/README.md): admission on actual use, the victims Core picks under memory
// pressure, and the replay's bookkeeping. The fixture's memory is a token budget; its next token follows from the
// whole sequence (prompt, then output), so a replay that loses or repeats a token changes every token after it.
#include "crit/core.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace crit::core;
namespace {
void require(bool value, const char* message) { if(!value) throw std::runtime_error(message); }

struct State {
    std::mutex mutex;
    std::uint32_t budget = 1000;    // the tokens the fixture's memory holds
    bool replayable = true;          // ModelInfo::replay_exact
    std::uint32_t decode_sleep_ms = 0;
    int pressure_calls = 0, opened = 0, failures = 0;
    std::string failure;
    // Per request id: its prompt and output limit as submitted, and the tokens published so far (commit's).
    std::map<std::uint64_t,std::pair<std::vector<Token>,std::uint32_t>> submitted;
    std::map<std::uint64_t,std::vector<Token>> published;
    std::vector<std::pair<std::uint64_t,std::uint32_t>> replays;   // (request, replayed) of every replay opened
    std::vector<std::uint64_t> preempted;                          // the request of every preempted retirement
    void fail(const std::string& what) { std::lock_guard lock(mutex); ++failures; if(failure.empty()) failure=what; }
};
// The token after `sequence`: a hash of the whole sequence, never the stop token 63.
Token next_token(const std::vector<Token>& sequence) {
    std::uint64_t h = 1469598103934665603ULL;
    for(auto t:sequence) { h ^= std::uint64_t(t); h *= 1099511628211ULL; }
    return Token(h % 60) + 1;
}
struct Sequence final : Session {
    RequestView view;
    std::vector<Token> tokens;       // the prompt consumed, then the output accepted since it was opened
    std::vector<Token> staged;
    std::uint32_t staged_prompt = 0;
    explicit Sequence(const RequestView& v) : view(v) {}
    std::uint32_t prompt() const { return std::uint32_t(view.prompt.size()); }
    // Its next step's memory: the whole prompt from admission on, then what it holds and one more token.
    std::uint32_t need() const { return std::max<std::uint32_t>(prompt(), std::uint32_t(tokens.size())) + 1; }
};
struct Fixture final : Model {
    std::shared_ptr<State> state;
    std::vector<Sequence*> open_sessions;
    explicit Fixture(std::shared_ptr<State> s) : state(std::move(s)) {}
    ModelInfo info() const override {
        ModelInfo i{"preemption.fixture",128,256,16,{63},true,false,4,{},true};
        i.replay_exact = state->replayable;
        return i;
    }
    std::uint32_t used() const {
        std::uint32_t total = 0;
        for(const auto* s:open_sessions) total += s->need();
        return total;
    }
    // On actual use: the prompt and one token now, beside what the open sessions need for their next step.
    Admission admission(const RequestView& v) override {
        const auto need = std::uint32_t(v.prompt.size()) + 1;
        if(std::uint32_t(v.prompt.size()) + v.output_tokens > state->budget) return Admission::infeasible;
        if(!state->replayable) {   // without replay: every request's whole output, as reserving models admit
            std::uint32_t total = 0;
            for(const auto* s:open_sessions) total += s->prompt() + s->view.output_tokens;
            return total + std::uint32_t(v.prompt.size()) + v.output_tokens <= state->budget ? Admission::ready
                                                                                             : Admission::deferred;
        }
        return used() + need <= state->budget ? Admission::ready : Admission::deferred;
    }
    std::unique_ptr<Session> open(const RequestView& v) override {
        auto s = std::make_unique<Sequence>(v);
        std::lock_guard lock(state->mutex);
        ++state->opened;
        const auto& [prompt, output] = state->submitted.at(v.key.request);
        const auto& published = state->published[v.key.request];
        // A replay's prompt is its own prompt, then every token published so far; its limit is what remains.
        if(v.replayed != published.size()) state->failure = "replayed is not the tokens published";
        if(v.prompt.size() != prompt.size() + v.replayed) state->failure = "replay prompt length";
        if(!std::equal(prompt.begin(), prompt.end(), v.prompt.begin()) ||
           !std::equal(published.begin(), published.end(), v.prompt.begin() + std::ptrdiff_t(prompt.size())))
            state->failure = "replay prompt is not prompt then published output";
        if(v.output_tokens != output - v.replayed) state->failure = "replay output limit";
        if(v.replayed) state->replays.push_back({v.key.request, v.replayed});
        open_sessions.push_back(s.get());
        return s;
    }
    RowProgress prefill(const WorkItem& item) override {
        auto& s = static_cast<Sequence&>(*item.session);
        const auto start = std::uint32_t(s.tokens.size());
        const auto count = std::min(item.budget.prefill_tokens, s.prompt() - start);
        s.staged_prompt = count;
        s.staged.clear();
        const bool complete = start + count == s.prompt();
        if(complete) s.staged.push_back(next_token(std::vector<Token>(s.view.prompt.begin(), s.view.prompt.end())));
        return {item.key, {count, complete, s.staged}};
    }
    std::vector<RowProgress> decode(std::span<const WorkItem> items) override {
        if(state->decode_sleep_ms) std::this_thread::sleep_for(std::chrono::milliseconds(state->decode_sleep_ms));
        std::vector<RowProgress> rows;
        for(const auto& item:items) {
            auto& s = static_cast<Sequence&>(*item.session);
            s.staged_prompt = 0;
            std::vector<Token> sequence(s.view.prompt.begin(), s.view.prompt.end());
            sequence.insert(sequence.end(), s.tokens.begin() + s.prompt(), s.tokens.end());
            s.staged.assign(1, next_token(sequence));
            rows.push_back({item.key, {0, true, s.staged}});
        }
        return rows;
    }
    void commit(std::span<const CommitDecision> decisions) override {
        std::lock_guard lock(state->mutex);
        for(const auto& d:decisions) {
            auto& s = static_cast<Sequence&>(*d.session);
            // The prompt it consumed goes in first; every accepted token follows (the pending one is written by
            // the next decode, which the fixture's need already counts).
            s.tokens.insert(s.tokens.end(), s.view.prompt.begin() + std::ptrdiff_t(s.tokens.size()),
                            s.view.prompt.begin() + std::ptrdiff_t(s.tokens.size() + s.staged_prompt));
            s.tokens.insert(s.tokens.end(), s.staged.begin(), s.staged.begin() + d.accepted);
            auto& published = state->published[d.key.request];
            published.insert(published.end(), s.staged.begin(), s.staged.begin() + d.accepted);
        }
    }
    void retire(RequestKey key, Session& session, Finish finish) override {
        auto* s = &static_cast<Sequence&>(session);
        open_sessions.erase(std::find(open_sessions.begin(), open_sessions.end(), s));
        std::lock_guard lock(state->mutex);
        if(finish == Finish::preempted) state->preempted.push_back(key.request);
    }
    std::uint64_t pressure(std::span<const Occupancy> open) override {
        std::lock_guard lock(state->mutex);
        ++state->pressure_calls;
        if(open.size() != open_sessions.size()) state->failure = "pressure without every open session";
        std::uint32_t total = 0;
        for(const auto& o:open) {
            const auto& s = static_cast<const Sequence&>(*o.session);
            // Core's count is the fixture's own: the prompt consumed and the output accepted since it opened.
            if(o.tokens != s.tokens.size()) state->failure = "occupancy tokens differ from the sequence's";
            total += s.need();
        }
        return total > state->budget ? total - state->budget : 0;
    }
    std::uint64_t held(const Session& session) override { return static_cast<const Sequence&>(session).need(); }
};

std::unique_ptr<Engine> engine(const std::shared_ptr<State>& state, std::uint32_t pending_ms = 3000) {
    Profile p{256,16,1<<20,1<<20,4,8,pending_ms};
    return std::make_unique<Engine>(p, [state](const Profile&, Resources&) { return std::make_unique<Fixture>(state); });
}
std::vector<Token> prompt(Token first, std::size_t length) {
    std::vector<Token> p;
    for(std::size_t i = 0; i < length; ++i) p.push_back(Token((first + Token(i) * 7) % 60) + 1);
    return p;
}
struct Run { std::vector<Result> results; std::shared_ptr<State> state; };
// Submits each (prompt, output, priority) in order, a few ms apart, and waits for every result.
Run run(std::uint32_t budget, const std::vector<std::tuple<std::vector<Token>,std::uint32_t,std::int32_t>>& requests,
        bool replayable = true, std::uint32_t sleep_ms = 0, std::uint32_t pending_ms = 3000) {
    auto state = std::make_shared<State>();
    state->budget = budget; state->replayable = replayable; state->decode_sleep_ms = sleep_ms;
    auto e = engine(state, pending_ms);
    std::vector<Handle> handles;
    for(const auto& [p, output, priority]:requests) {
        RequestOptions options;
        options.priority = priority;
        {
            std::lock_guard lock(state->mutex);
            state->submitted[std::uint64_t(handles.size() + 1)] = {p, output};
        }
        handles.push_back(e->submit(p, output, std::move(options)));
        require(handles.back().id() == handles.size(), "fixture expects request ids in submission order");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    Run found{{}, state};
    for(auto& h:handles) found.results.push_back(h.wait());
    require(state->failure.empty(), state->failure.c_str());
    return found;
}
std::uint32_t preemptions(const Run& r) {
    std::uint32_t n = 0;
    for(const auto& result:r.results) n += result.timing.preemptions;
    return n;
}

// Requests that outgrow the memory are preempted and replayed, and every reply is the one an unpressed run gives.
void replay() {
    std::vector<std::tuple<std::vector<Token>,std::uint32_t,std::int32_t>> requests;
    for(Token i = 0; i < 4; ++i) requests.push_back({prompt(i * 5 + 3, 6 + std::size_t(i)), 40, 0});
    // 1 ms a decode step: the requests are all submitted while the first still decodes.
    const auto plenty = run(1000, requests, true, 1), pressed = run(70, requests, true, 1);
    require(preemptions(plenty) == 0, "an unpressed run preempted");
    require(preemptions(pressed) > 0, "a pressed run never preempted");
    require(pressed.state->opened == int(requests.size() + pressed.state->preempted.size()),
            "a preempted request was not opened again");
    require(!pressed.state->replays.empty(), "no replay carried accepted tokens");
    for(std::size_t i = 0; i < requests.size(); ++i) {
        require(pressed.results[i].finish == Finish::length, "a replayed request did not finish");
        require(pressed.results[i].tokens == plenty.results[i].tokens, "a replay changed a reply");
        require(pressed.results[i].tokens.size() == 40, "a replay lost or repeated output");
    }
}
// The victim is the lowest priority first, though it is the oldest, and it waits without its pending deadline.
void priority() {
    // Two requests at their longest fit; the third, submitted last at a lower priority, is the one preempted, and it
    // waits past its 50 ms pending deadline (5 ms a decode step) for the others to end.
    const auto r = run(100, {{prompt(1, 8), 40, 0}, {prompt(2, 8), 40, 0}, {prompt(3, 8), 40, 5}}, true, 5, 50);
    for(auto request:r.state->preempted) require(request == 3, "a higher priority request was preempted");
    require(!r.state->preempted.empty(), "no preemption");
    for(const auto& result:r.results) require(result.finish == Finish::length, "a request did not finish");
}
// Among equal priorities and prices, the youngest.
void youngest() {
    const auto r = run(60, {{prompt(4, 8), 40, 0}, {prompt(5, 8), 40, 0}}, true, 1);
    require(!r.state->preempted.empty(), "no preemption");
    for(auto request:r.state->preempted) require(request == 2, "the older request was preempted");
    require(r.results[0].timing.preemptions == 0 && r.results[1].timing.preemptions > 0, "timing counts preemptions");
}
// A model that does not declare replay exact is never asked, and no request is preempted.
void opt_in() {
    const auto r = run(60, {{prompt(6, 8), 20, 0}, {prompt(7, 8), 20, 0}, {prompt(8, 8), 20, 0}}, false);
    require(r.state->pressure_calls == 0, "pressure asked of a model without replay_exact");
    require(r.state->preempted.empty() && preemptions(r) == 0, "a request was preempted without replay_exact");
}
}
int main(int argc, char** argv) {
    try {
        const std::string only = argc > 1 ? argv[1] : "";
        const std::vector<std::pair<std::string,std::function<void()>>> tests{
            {"preemption_replay", replay}, {"preemption_priority", priority}, {"preemption_youngest", youngest},
            {"preemption_opt_in", opt_in}};
        bool found = false;
        for(const auto& [name, test]:tests) if(only.empty() || only == name) {
            test(); found = true; std::cout << "crit preemption passed: " << name << std::endl;
        }
        require(found, "unknown test");
    } catch(const std::exception& e) { std::cerr << e.what() << std::endl; return 1; }
}
