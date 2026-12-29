#include "crit/core.h"
#include "../../inference/core/src/runtime/clock.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace crit::core;
namespace {
void require(bool value, const char* message) { if(!value) throw std::runtime_error(message); }
template<class F> void rejects(F action, std::string_view text) {
    try { action(); } catch(const std::exception& e) {
        require(std::string_view(e.what()).find(text)!=std::string_view::npos,"unexpected rejection"); return;
    }
    throw std::runtime_error("expected rejection missing");
}
// Release contract: once wait()/wait_output() returns, or a handle's destructor returns, the request's host charges
// are already back in the ledger as seen from that thread.
bool settled(const Engine& e) { return e.usage(Memory::host).live==0; }
struct State {
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<bool> admit_enabled{false}, release_work{false};
    // closed counts destroyed sessions: a session ends when Core destroys it.
    std::atomic<int> initialized{0}, opened{0}, closed{0}, destroyed{0}, unsafe{0}, retired{0};
    std::optional<Resources> ledger; // a retained copy, which outlives the engine
    std::atomic<int> score_calls{0};
    std::atomic<bool> release_score{false};
    bool hold_work=false, hold_score=false, scoring=true, hold_close=false;
    bool mixed=false;
    std::uint32_t prefill_quantum=1;
    std::vector<std::size_t> prefills_at_open;
    std::vector<std::vector<WorkBudget>> mixed_groups;
    std::vector<std::vector<RequestKey>> mixed_keys;
    std::atomic_bool release_blocked{false};
    std::atomic<int> blocked_checks{0};
    bool close_entered=false, release_close=false;
    std::string fault;
    std::uint32_t declared_concurrency=8;
    bool work_entered=false, score_entered=false;
    bool hold_admission=false, admission_entered=false;   // a deferred 89's admission check waits for release
    std::atomic<bool> release_admission{false};
    int opened_at_score=0;
    std::vector<RequestKey> opened_keys;
    std::vector<std::uint64_t> prefill_order;
    std::vector<std::vector<std::uint64_t>> groups;
    std::map<std::uint64_t,std::vector<Token>> committed;
    void wait_for(const std::function<bool()>& predicate) {
        std::unique_lock lock(mutex);
        require(cv.wait_for(lock,std::chrono::seconds(3),predicate),"fixture boundary wait expired");
    }
};
struct FixtureSession final:Session {
    std::shared_ptr<State> state;
    RequestView view;
    Reservation storage;
    std::uint32_t frontier=0, staged_frontier=0, generated=0;
    std::vector<Token> candidates;
    FixtureSession(std::shared_ptr<State> s, RequestView v, Resources& resources):
        state(std::move(s)),view(v),storage(resources.reserve(Memory::device,4)) {
        ++state->opened;
        std::lock_guard lock(state->mutex); state->opened_keys.push_back(v.key);
        state->prefills_at_open.push_back(state->prefill_order.size()); state->cv.notify_all();
    }
    ~FixtureSession() override {
        std::unique_lock lock(state->mutex);
        if(state->hold_close) {
            state->close_entered=true; state->cv.notify_all();
            if(!state->cv.wait_for(lock,std::chrono::seconds(3),[&]{return state->release_close;})) ++state->unsafe;
        }
        ++state->closed; ++state->destroyed;
        state->cv.notify_all();
    }
};
struct ScoreContext final:RequestContext {
    float value=-0.75F;
    std::size_t host_bytes() const noexcept override { return sizeof(value); }
};
struct FixtureModel final:Model {
    std::shared_ptr<State> state;
    Resources& resources;
    Reservation weights;
    Reservation score_storage;
    FixtureModel(std::shared_ptr<State> s, Resources& r):state(std::move(s)),resources(r),
        weights(r.reserve(Memory::device,12)) { state->ledger=r; ++state->initialized; }
    ModelInfo info() const override {
        if(state->fault=="info_throw") throw std::runtime_error("injected declaration failure");
        ModelInfo result{"independent.concurrent.contract.fixture",128,64,8,{63},true,state->scoring,state->declared_concurrency,{},true};
        result.mixed_batches=state->mixed;
        result.decode_token_work=3;
        result.prefill_work_quantum=state->prefill_quantum;
        return result;
    }
    Admission admission(const RequestView& v) override {
        if(v.prompt.front()==90) return Admission::infeasible;
        if(v.prompt.front()==89 && !state->release_blocked) {
            std::unique_lock lock(state->mutex); ++state->blocked_checks; state->cv.notify_all();
            if(state->hold_admission && !state->release_admission) {   // Core's worker waits here, inside admit()
                state->admission_entered=true; state->cv.notify_all();
                require(state->cv.wait_for(lock,std::chrono::seconds(3),[&]{return state->release_admission.load();}),
                        "fixture admission wait expired");
            }
            return Admission::deferred;
        }
        return state->admit_enabled ? Admission::ready : Admission::deferred;
    }
    std::unique_ptr<Session> open(const RequestView& view) override {
        score_storage={};
        if(state->fault=="open_throw") throw std::runtime_error("injected open failure");
        return std::make_unique<FixtureSession>(state,view,resources);
    }
    RowProgress prefill(const WorkItem& item) override {
        auto& s=static_cast<FixtureSession&>(*item.session);
        require(s.view.key==item.key,"prefill crossed request identity");
        s.staged_frontier=s.frontier+item.budget.prefill_tokens;
        s.candidates.clear();
        {
            std::unique_lock lock(state->mutex); state->prefill_order.push_back(item.key.request); state->cv.notify_all();
            // The first request's work stays in flight until the test releases it.
            if(state->hold_work && item.key.request==1) {
                state->work_entered=true; state->cv.notify_all();
                require(state->cv.wait_for(lock,std::chrono::seconds(3),[&]{return state->release_work.load();}),"fixture work wait expired");
            }
        }
        auto consumed=item.budget.prefill_tokens;
        if(state->fault=="prefill_shape") ++consumed;
        return {item.key,{consumed,s.staged_frontier==s.view.prompt.size(),s.candidates}};
    }
    std::vector<RowProgress> decode(std::span<const WorkItem> items) override {
        std::vector<RowProgress> rows;
        std::vector<std::uint64_t> group;
        for(const auto& item:items) {
            auto& s=static_cast<FixtureSession&>(*item.session);
            require(s.view.key==item.key && item.budget.prefill_complete && !item.budget.prefill_tokens,"decode membership/state mismatch");
            const auto count=std::min(item.budget.output_tokens,std::uint32_t(s.view.prompt.front()%3+1));
            s.candidates.resize(count);
            for(std::uint32_t i=0;i<count;++i) s.candidates[i]=s.view.prompt.front()+1+Token(s.generated+i);
            if(state->fault=="token_range") s.candidates.front()=128;
            if(state->fault=="output_budget") s.candidates.resize(item.budget.output_tokens+1,1);
            if(state->fault=="stalled") s.candidates.clear();
            rows.push_back({item.key,{0,true,s.candidates}}); group.push_back(item.key.request);
        }
        {
            std::lock_guard lock(state->mutex); state->groups.push_back(group); state->cv.notify_all();
        }
        std::reverse(rows.begin(),rows.end()); // Returned order must not define identity.
        if(state->fault=="stale") ++rows.front().key.generation;
        if(state->fault=="duplicate" && rows.size()>1) rows.back().key=rows.front().key;
        if(state->fault=="missing") rows.pop_back();
        return rows;
    }
    std::vector<RowProgress> execute(std::span<const WorkItem> items) override {
        std::vector<RowProgress> rows;
        std::vector<WorkBudget> budgets;
        for(const auto& item:items) {
            budgets.push_back(item.budget);
            auto bounded=item;
            bounded.budget.output_tokens=std::min(item.budget.output_tokens,item.budget.token_work);
            auto row=item.budget.prefill_complete ? decode(std::span<const WorkItem>(&bounded,1)).front() : prefill(item);
            row.progress.token_work=item.budget.prefill_complete ? std::uint32_t(row.progress.tokens.size()) : row.progress.prompt_tokens;
            if(!item.budget.prefill_complete && state->prefill_quantum>1)
                row.progress.token_work=(row.progress.prompt_tokens+state->prefill_quantum-1)/state->prefill_quantum*state->prefill_quantum;
            if(state->fault=="mixed_work") row.progress.token_work=item.budget.token_work+1;
            if(state->fault=="mixed_zero") row.progress.token_work=0;
            rows.push_back(row);
        }
        {
            std::lock_guard lock(state->mutex); state->mixed_groups.push_back(budgets);
            std::vector<RequestKey> keys;
            for(const auto& item:items) keys.push_back(item.key);
            state->mixed_keys.push_back(std::move(keys));
        }
        std::reverse(rows.begin(),rows.end());
        if(state->fault=="mixed_stale") ++rows.front().key.generation;
        if(state->fault=="mixed_duplicate" && rows.size()>1) rows.back().key=rows.front().key;
        return rows;
    }
    void commit(std::span<const CommitDecision> group) override {
        // Failure may mutate one session. Core must publish none of this group.
        if(state->fault=="commit_throw" && !static_cast<FixtureSession&>(*group.front().session).candidates.empty()) {
            ++static_cast<FixtureSession&>(*group.front().session).generated;
            throw std::runtime_error("injected grouped commit failure");
        }
        std::lock_guard lock(state->mutex);
        for(const auto& decision:group) {
            auto& s=static_cast<FixtureSession&>(*decision.session);
            require(s.view.key==decision.key && decision.accepted<=s.candidates.size(),"invalid commit mapping");
            require(!decision.cancelled || (decision.terminal && !decision.accepted),"cancelled commit not terminal/empty");
            auto& history=state->committed[decision.key.request];
            history.insert(history.end(),s.candidates.begin(),s.candidates.begin()+decision.accepted);
            s.generated+=decision.accepted; s.frontier=s.staged_frontier;
            std::fill(s.candidates.begin(),s.candidates.end(),-1); // Invalidate every borrowed row.
        }
    }
    void retire(RequestKey key, Session& session, Finish) override {
        require(key==static_cast<FixtureSession&>(session).view.key,"retirement crossed generation");
        ++state->retired;
    }
    std::vector<float> score_request(std::span<const Token> prompt,std::uint32_t first,const RequestOptions& options) override {
        float value=-0.25F;
        if(options.context) {
            const auto* context=dynamic_cast<const ScoreContext*>(options.context.get());
            require(context!=nullptr,"wrong score context");
            value=context->value;
        }
        // Reserve the deliberately oversized returned scratch until the next request callback.
        score_storage={};
        score_storage=resources.reserve(Memory::host,64*sizeof(float));
        std::vector<float> scores; scores.reserve(64); scores.resize(prompt.size()-first,value);
        {
            std::unique_lock lock(state->mutex);
            require(state->opened==state->closed,"scoring overlapped live generation state");
            ++state->score_calls; state->score_entered=true; state->opened_at_score=state->opened.load(); state->cv.notify_all();
            if(state->hold_score) require(state->cv.wait_for(lock,std::chrono::seconds(3),[&]{return state->release_score.load();}),"fixture scoring wait expired");
        }
        if(state->fault=="score_throw") throw std::runtime_error("injected scoring failure");
        if(state->fault=="score_count") scores.push_back(value);
        if(state->fault=="score_nan") scores.front()=std::numeric_limits<float>::quiet_NaN();
        return scores;
    }
};
Profile profile(std::uint32_t concurrency=3, std::uint32_t pending=3) { return {64,2,8192,8192,concurrency,pending,3000}; }
std::unique_ptr<Engine> engine(const std::shared_ptr<State>& state, Profile p=profile()) {
    return std::make_unique<Engine>(p,[state](const Profile&,Resources& resources){
        return std::make_unique<FixtureModel>(state,resources);
    });
}
std::vector<Token> expected(Token start, std::uint32_t count) {
    std::vector<Token> v; for(std::uint32_t i=0;i<count;++i) v.push_back(start+1+Token(i)); return v;
}
void mixed_batches() {
    for(auto cap:{1U,3U,7U}) {
        auto s=std::make_shared<State>(); s->mixed=true;
        auto p=profile(); p.max_batch_tokens=cap; p.host_limit=131072;
        auto e=engine(s,p);
        auto a=e->submit({1},7), b=e->submit(std::vector<Token>(12,10),5), c=e->submit({20,20,20},8);
        s->admit_enabled=true;
        const auto ra=a.wait(), rb=b.wait(), rc=c.wait();
        require(ra.tokens==expected(1,7) && rb.tokens==expected(10,5) && rc.tokens==expected(20,8),"mixed output differs from separate scheduling");
        bool mixed=false;
        for(const auto& group:s->mixed_groups) {
            std::uint32_t used=0; bool prefill=false, decode=false;
            for(const auto& budget:group) {
                used+=budget.token_work;
                prefill|=!budget.prefill_complete; decode|=budget.prefill_complete;
                require(budget.token_work && budget.prefill_tokens<=budget.token_work,"invalid row work grant");
            }
            require(used<=cap,"aggregate mixed token quota exceeded");
            mixed|=prefill && decode;
        }
        if(cap>=3) require(mixed,"prefill and decode never shared a group");
        require(ra.timing.prefill_tokens==1 && rb.timing.prefill_tokens==12,"mixed prompt ledger changed");
        e.reset(); require(s->closed==3 && !s->unsafe,"mixed retirement failed");
    }
    auto unsupported=std::make_shared<State>(); auto p=profile(); p.max_batch_tokens=4;
    rejects([&]{engine(unsupported,p);},"mixed token work");
    for(const auto* fault:{"mixed_work","mixed_zero","mixed_stale","mixed_duplicate"}) {
        auto s=std::make_shared<State>(); s->mixed=true; s->fault=fault;
        auto e=engine(s,p); auto a=e->submit({1,1},3), b=e->submit({10,10},3);
        s->admit_enabled=true;
        rejects([&]{a.wait();}, fault==std::string_view("mixed_work") || fault==std::string_view("mixed_zero") ? "token work" : "identity");
        rejects([&]{b.wait();}, fault==std::string_view("mixed_work") || fault==std::string_view("mixed_zero") ? "token work" : "identity");
        require(s->committed.empty(),"invalid mixed group published");
        e.reset(); require(!s->unsafe,"failed mixed group released live state");
    }
    {
        auto s=std::make_shared<State>(); s->mixed=true; s->hold_work=true;
        auto e=engine(s,p); auto a=e->submit({1,1},3), b=e->submit({10,10},3);
        s->admit_enabled=true;
        s->wait_for([&]{return s->work_entered;});
        b.cancel();
        { std::lock_guard lock(s->mutex); s->release_work=true; s->cv.notify_all(); }
        const auto cancelled=b.wait();
        require(cancelled.finish==Finish::cancelled && cancelled.tokens.empty(),"mixed cancellation published tokens");
        require(a.wait().tokens==expected(1,3),"mixed cancellation changed another row");
        e.reset(); require(!s->unsafe,"mixed cancellation freed live state");
    }
    {
        auto s=std::make_shared<State>(); s->mixed=true; s->fault="commit_throw";
        auto e=engine(s,p); auto a=e->submit({1},3), b=e->submit({10},3);
        s->admit_enabled=true;
        std::vector<Token> published;
        rejects([&]{a.wait([&](Token t){published.push_back(t);});},"grouped commit");
        rejects([&]{b.wait();},"grouped commit");
        require(published.empty(),"failed mixed commit published tokens");
        e.reset(); require(!s->unsafe,"mixed commit failure freed live state");
    }
}
void identities_and_fairness() {
    auto s=std::make_shared<State>(); auto e=engine(s);
    auto a=e->submit({1,1,1,1,1,1},7), b=e->submit({10,10,10,10,10,10},5), c=e->submit({20,20,20,20,20,20},8);
    require(a.id()==1 && b.id()==2 && c.id()==3,"request identities not monotonic");
    s->admit_enabled=true;
    const auto ra=a.wait(), rb=b.wait(), rc=c.wait();
    require(ra.request_id==1 && ra.tokens==expected(1,7) && rb.tokens==expected(10,5) && rc.tokens==expected(20,8),"independent histories/budgets crossed");
    for(const auto* r:{&ra,&rb,&rc})
        require(r->timing.prefill_tokens==6 && r->timing.first_token_ns<=r->timing.total_ns && r->timing.decode_steps>0,
                "concurrent phase timing wrong");
    {
        std::lock_guard lock(s->mutex);
        require(s->prefill_order==std::vector<std::uint64_t>({1,2,3,1,2,3,1,2,3}),"multi-prefill rotation failed");
        require(std::any_of(s->groups.begin(),s->groups.end(),[](const auto& v){return v.size()==3;}),"compact multi-row execution never occurred");
        require(s->committed[1]==ra.tokens && s->committed[2]==rb.tokens && s->committed[3]==rc.tokens,"publication did not preserve commit copies");
    }
    require(s->initialized==1 && s->opened==3 && s->closed==3 && s->unsafe==0,"shared backend/request ownership failed");
    require(e->usage(Memory::device).live==12 && settled(*e),"completed handles left request storage");
    auto next=e->submit({30},2); const auto id=next.id(); require(next.wait().tokens==expected(30,2) && id==4,"engine not reusable");
    { std::lock_guard lock(s->mutex); require(s->opened_keys.back().generation==2,"reused lane lost generation"); }
    e.reset(); require(s->destroyed==4 && s->unsafe==0,"final session ownership failed");
}
void prefill_decode_interleave() {
    auto s=std::make_shared<State>(); auto e=engine(s,profile(2,1));
    auto a=e->submit({1},8), b=e->submit(std::vector<Token>(12,20),3); s->admit_enabled=true;
    require(a.wait().tokens==expected(1,8) && b.wait().tokens==expected(20,3),"mixed prompt lengths failed");
    // The short request completed while long prefill still rotated through chunks.
    std::lock_guard lock(s->mutex);
    require(s->groups.size()>2 && s->groups.front()==std::vector<std::uint64_t>({1}),"decode did not interleave with staged prefill");
}
void queued_cancel_and_limits() {
    auto s=std::make_shared<State>(); auto e=engine(s,profile(1,1));
    auto a=e->submit({1},2), b=e->submit({10},2);
    rejects([&]{ e->submit({20},2); },"allowance");
    b.cancel(); require(b.wait().finish==Finish::cancelled && s->opened==0,"queued cancellation opened model state");
    auto c=e->submit({20},2); s->admit_enabled=true;
    require(a.wait().tokens==expected(1,2) && c.wait().tokens==expected(20,2),"FIFO after queued cancellation failed");
}
void pending_timeout() {
    auto s=std::make_shared<State>(); auto p=profile(1,0); p.pending_timeout_ms=20; auto e=engine(s,p);
    auto a=e->submit({1},2); rejects([&]{a.wait();},"pending request deadline");
    require(s->opened==0,"queue expiry touched physical state");
    s->admit_enabled=true; require(e->submit({10},2).wait().tokens==expected(10,2),"queue expiry poisoned healthy engine");
}
void retained_handles() {
    auto s=std::make_shared<State>(); s->admit_enabled=true; auto e=engine(s,profile(1,0));
    auto a=e->submit({1},2);
    s->wait_for([&]{return s->closed.load()==1;});
    rejects([&]{e->submit({10},2);},"allowance");
    require(e->usage(Memory::host).live>0,"unconsumed result was not charged");
    require(a.wait().tokens==expected(1,2),"retained result lost");
    require(settled(*e),"consumed result stayed charged");
    // A handle that kept the runtime alive shuts it down before its wait returns.
    auto b=e->submit({10},2); e.reset(); require(b.wait().tokens==expected(10,2) && s->unsafe==0,"handle did not retain runtime");
    require(s->ledger->usage(Memory::host).live==0 && s->ledger->usage(Memory::device).live==0,"runtime shutdown left charges");
}
void cancel_active_and_abandon() {
    auto s=std::make_shared<State>(); s->hold_work=true; s->admit_enabled=true; auto e=engine(s,profile(2,2));
    auto a=e->submit({1},6); s->wait_for([&]{return s->work_entered;});
    auto b=e->submit({10},7); a.cancel();
    { std::lock_guard lock(s->mutex); s->release_work=true; s->cv.notify_all(); }
    const auto result=a.wait();
    require(result.finish==Finish::cancelled && result.tokens.empty(),"cancelled pending work was published");
    require(b.wait().tokens==expected(10,7),"cancellation disrupted its neighbor");
    s->admit_enabled=false;
    { auto abandoned=e->submit({20},2); }
    require(s->opened==2 && s->unsafe==0,"abandoned queued handle opened state");
    require(settled(*e),"abandoned or cancelled handles retained request storage");
}
void streaming_cancel() {
    auto s=std::make_shared<State>(); s->admit_enabled=true; auto e=engine(s,profile(1,0));
    auto a=e->submit({1},30); bool signalled=false;
    const auto result=a.wait([&](Token){ if(!signalled) {signalled=true; a.cancel();} });
    require(signalled && !result.tokens.empty() && s->unsafe==0,"consumed streaming handle cancellation failed");
    // Commit races can finish before the callback. No promise of preempting a
    // committed window; final status may be length or cancelled.
}
void failed_completion_waits_for_close() {
    auto s=std::make_shared<State>(); s->fault="commit_throw"; s->hold_close=true;
    auto e=engine(s,profile(1,0));
    auto handle=e->submit({1},3); s->admit_enabled=true;
    auto waiter=std::async(std::launch::async,[request=std::move(handle)]() mutable {
        rejects([&]{request.wait();},"grouped commit");
    });
    s->wait_for([&]{return s->close_entered;});
    const auto before=waiter.wait_for(std::chrono::milliseconds(25));
    {
        std::lock_guard lock(s->mutex); s->release_close=true; s->cv.notify_all();
    }
    waiter.get();
    require(before==std::future_status::timeout,"failed handle completed before session close");
    require(s->closed==1 && s->destroyed==1 && s->unsafe==0 && e->usage(Memory::device).live==12,
            "failed completion retained settled session resources");
    require(settled(*e),"failed completion retained request storage");
}
void failed_group(std::string fault, std::string_view message) {
    auto s=std::make_shared<State>(); s->fault=std::move(fault); auto e=engine(s,profile(2,0));
    auto a=e->submit({1},3), b=e->submit({10},3); s->admit_enabled=true;
    std::vector<Token> seen;
    rejects([&]{a.wait([&](Token t){seen.push_back(t);});},message);
    rejects([&]{b.wait();},message);
    {
        std::lock_guard lock(s->mutex);
        // Earlier successful solo/batch groups remain published. Nothing from
        // the failed group may appear; commit failure need not undo model state.
        require(seen==s->committed[a.id()] && s->unsafe==0,"failed group published");
    }
    require(e->usage(Memory::device).live==12,"failed group retained settled sessions");
    require(settled(*e),"settled failure retained request storage after wait");
    rejects([&]{e->submit({20},1);},"unavailable");
}
void admission_and_stop() {
    auto s=std::make_shared<State>(); s->admit_enabled=true; auto e=engine(s,profile(1,1));
    rejects([&]{e->submit({90},2).wait();},"infeasible");
    auto a=e->submit({60},7); const auto result=a.wait();
    require(result.tokens==expected(60,3) && result.finish==Finish::stop,"per-row stop trimming failed");
    require(e->submit({1},0).wait().tokens.empty() && s->opened==1,"zero output opened state");
    rejects([&]{e->submit(std::vector<Token>(64,1),1);},"context");
    rejects([&]{e->submit({128},1);},"vocabulary");
    require(e->submit_score({1,2},1).wait().scores==std::vector<float>({-0.25F}),"scoring without a context");
}
void scoring_barrier() {
    auto s=std::make_shared<State>();
    auto p=profile(2,2); p.host_limit=1<<20; auto e=engine(s,p);
    auto a=e->submit({1},2);
    auto context=std::make_shared<ScoreContext>(); std::weak_ptr<ScoreContext> weak=context;
    RequestOptions options; options.context=context;
    auto b=e->submit_score({10,11,12},1,std::move(options)); context.reset();
    auto c=e->submit({20},2);
    require(s->score_calls==0 && !weak.expired(),"score ran before admission or lost its context");
    s->admit_enabled=true;
    const auto ra=a.wait(), rb=b.wait(), rc=c.wait();
    // The model itself checks that no generation session is live while it scores.
    require(s->opened_at_score==1 && s->score_calls==1,"a later generation passed the score barrier");
    require(ra.tokens==expected(1,2) && rc.tokens==expected(20,2),"scoring changed generation output");
    require(rb.scores==std::vector<float>({-0.75F,-0.75F}) && rb.tokens.empty() && rb.finish==Finish::length,"score values");
    require(rb.scores.capacity()<64,"model scratch capacity escaped into public result");
    require(weak.expired() && s->unsafe==0,"score context retained after its wait");
    std::lock_guard lock(s->mutex);
    require(s->opened_keys.back().lane==0 && s->opened_keys.back().generation==2,"scoring consumed a generation lane identity");
}
// A score queued behind a deferred head is cancelled without reaching the model; one that waits past the pending
// deadline expires without reaching it, and so does the generation queued behind it.
void scoring_pending(bool timeout) {
    auto s=std::make_shared<State>(); s->admit_enabled=true;
    auto p=profile(2,1); if(timeout) p.pending_timeout_ms=30; auto e=engine(s,p);
    if(timeout) {
        // Both wait past the deadline before Core's worker looks at its queue again: it is held in the head's
        // admission check while the score is queued and both deadlines pass, so one pass expires both. Let go at
        // once, the head's deadline fell first, and the score, heading the queue with no lane busy, ran before its
        // own (score_next): on a busy host one run in four.
        s->hold_admission=true;
        auto a=e->submit({89},2); s->wait_for([&]{return s->admission_entered;});
        auto b=e->submit_score({1,2},1);
        std::this_thread::sleep_for(std::chrono::milliseconds(60));   // past both requests' 30 ms
        { std::lock_guard lock(s->mutex); s->release_admission=true; s->cv.notify_all(); }
        rejects([&]{b.wait();},"pending request deadline"); rejects([&]{a.wait();},"pending request deadline");
        require(s->score_calls==0,"cancelled or expired score invoked model");
        s->release_blocked=true;
    } else {
        auto a=e->submit({89},2); s->wait_for([&]{return s->blocked_checks>=1;});
        auto b=e->submit_score({1,2},1);
        b.cancel(); require(b.wait().finish==Finish::cancelled,"queued score cancellation ignored");
        require(s->score_calls==0,"cancelled or expired score invoked model");
        s->release_blocked=true;
        require(a.wait().tokens==expected(89,2),"removed score still blocked its head");
    }
    require(e->submit({20},2).wait().tokens==expected(20,2),"removed score still blocked later generation");
    require(e->submit_score({1,2},1).wait().scores==std::vector<float>({-0.25F}),"queued score failure poisoned engine");
}
void scoring_active_cancel() {
    auto s=std::make_shared<State>(); s->admit_enabled=true; s->hold_score=true; auto e=engine(s,profile(1,1));
    auto a=e->submit_score({1,2,3},1); s->wait_for([&]{return s->score_entered;});
    auto b=e->submit({20},2); a.cancel(); s->release_score=true; s->cv.notify_all();
    const auto result=a.wait();
    require(result.finish==Finish::cancelled && result.scores.empty(),"active cancelled score published values");
    require(b.wait().tokens==expected(20,2),"score cancellation poisoned generation");
    require(settled(*e),"cancelled score retained request storage");
}
void scoring_failure(std::string fault,std::string_view message) {
    auto s=std::make_shared<State>(); s->admit_enabled=true; s->hold_score=true; s->fault=std::move(fault);
    auto e=engine(s,profile(1,1));
    auto context=std::make_shared<ScoreContext>(); std::weak_ptr<ScoreContext> weak=context;
    RequestOptions options; options.context=context;
    auto a=e->submit_score({1,2,3},1,std::move(options)); context.reset();
    s->wait_for([&]{return s->score_entered;});
    auto b=e->submit({20},2); s->release_score=true; s->cv.notify_all();
    rejects([&]{a.wait();},message); rejects([&]{b.wait();},message);
    require(s->opened==0,"failed score admitted later generation");
    rejects([&]{e->submit({1},1);},"unavailable");
    require(weak.expired(),"failed score kept its context");
}
void scoring_capability_and_budget() {
    auto s=std::make_shared<State>(); s->scoring=false; auto e=engine(s);
    rejects([&]{e->submit_score({1,2},1);},"scoring capability");
    // An unconsumed result keeps its charge, so a score that does not fit is refused at submission.
    auto limited=std::make_shared<State>(); limited->admit_enabled=true;
    auto p=profile(1,1); p.host_limit=20; auto tight=engine(limited,p);
    auto a=tight->submit({1},2); limited->wait_for([&]{return limited->closed.load()==1;});
    rejects([&]{tight->submit_score({1,2,3},1);},"ceiling");
    require(a.wait().tokens==expected(1,2),"score admission consumed generation entitlement");
}
void startup_declarations() {
    auto s=std::make_shared<State>(); s->declared_concurrency=1;
    rejects([&]{engine(s,profile(2,0));},"concurrency declaration");
    auto p=profile(); p.max_concurrency=max_request_concurrency+1;
    rejects([&]{engine(s,p);},"profile");
    p=profile(); p.batch_policy=BatchPolicy::decode_first;
    rejects([&]{engine(s,p);},"profile");
    auto failing=std::make_shared<State>(); failing->fault="info_throw";
    rejects([&]{engine(failing);},"declaration failure");
}
void staging_ceiling() {
    auto s=std::make_shared<State>(); auto p=profile(2,0); p.host_limit=28;
    auto e=engine(s,p);
    auto a=e->submit({1},3);
    rejects([&]{e->submit({10},3);},"ceiling");
    s->admit_enabled=true;
    require(a.wait().tokens==expected(1,3),"rejected admission starved accepted work");
    require(settled(*e),"completed staging reservation was retained");
    require(e->submit({10},3).wait().tokens==expected(10,3),"failed admission consumed an allowance");
    require(s->unsafe==0 && e->usage(Memory::host).peak==28,"staging entitlement escaped the ceiling");
}
void overload_preserves_active_budget() {
    auto s=std::make_shared<State>(); s->hold_work=true; s->admit_enabled=true;
    auto p=profile(1,0); p.host_limit=220;
    auto e=engine(s,p);
    auto active=e->submit({1},3);
    s->wait_for([&]{return s->work_entered;});
    const auto before=e->usage(Memory::host);
    rejects([&]{e->submit({10},50);},"allowance");
    const auto after=e->usage(Memory::host);
    // Peak detects even a short-lived reservation by the rejected submission.
    require(before.live==after.live && before.peak==after.peak,"overload charged the active request's budget");
    { std::lock_guard lock(s->mutex); s->release_work=true; s->cv.notify_all(); }
    require(active.wait().tokens==expected(1,3),"overload failed accepted work");
    require(e->submit({10},3).wait().tokens==expected(10,3),"overload poisoned the engine");
}
void scaled_batches() {
    auto s=std::make_shared<State>(); s->mixed=true; s->declared_concurrency=32;
    auto p=profile(32,0); p.host_limit=4*1024*1024; p.max_batch_tokens=64;
    auto e=engine(s,p); std::vector<Handle> requests;
    for(int i=0;i<32;++i) requests.push_back(e->submit({Token(i%20+1)},3));
    s->admit_enabled=true;
    for(int i=0;i<32;++i) require(requests[i].wait().tokens==expected(Token(i%20+1),3),"large batch output mismatch");
    std::lock_guard lock(s->mutex);
    require(std::any_of(s->mixed_keys.begin(),s->mixed_keys.end(),[](const auto& group){return group.size()==32;}) && s->unsafe==0,
            "large batch never ran as one group");
}
void padded_prefill() {
    for(auto policy:{BatchPolicy::fair,BatchPolicy::decode_first})
    for(auto budget:{4u,5u,9u}) {
        auto s=std::make_shared<State>();s->mixed=true;s->prefill_quantum=4;
        auto p=profile(3,0);p.prefill_chunk=5;p.max_batch_tokens=budget;p.batch_policy=policy;
        p.prefill_starvation_steps=1;
        auto e=engine(s,p);
        auto a=e->submit({1},20),b=e->submit(std::vector<Token>(9,10),4),c=e->submit({20,21,22},3);
        s->admit_enabled=true;
        require(a.wait().tokens==expected(1,20) && b.wait().tokens==expected(10,4) &&
                c.wait().tokens==expected(20,3),"padded prefill changed results");
        bool padded=false,small_decode=false;
        for(const auto& group:s->mixed_groups) {
            unsigned used=0;
            for(const auto& row:group) {
                used+=row.token_work;
                if(!row.prefill_complete) {
                    require(row.token_work%4==0 && row.prefill_tokens<=5 && row.prefill_tokens<=row.token_work,
                            "prefill padding was not granted separately from input");
                    padded|=row.token_work>row.prefill_tokens;
                } else small_decode|=row.token_work<4;
            }
            require(used<=budget,"padded prefill exceeded total work budget");
        }
        require(padded && small_decode,"fixture missed padded prefill or small decode grants");
        e.reset();require(!s->unsafe,"padded prefill released live state");
    }
    for(auto quantum:{0u,5u,std::numeric_limits<std::uint32_t>::max()}) {
        auto s=std::make_shared<State>();s->mixed=true;s->prefill_quantum=quantum;
        auto p=profile();p.max_batch_tokens=4;
        rejects([&]{engine(s,p);},"prefill work quantum");
    }
}
void decode_priority() {
    auto s=std::make_shared<State>(); s->mixed=true;
    auto p=profile(2,0); p.max_batch_tokens=1; p.batch_policy=BatchPolicy::decode_first; p.prefill_starvation_steps=2;
    auto e=engine(s,p); auto a=e->submit({1},20), b=e->submit({10,11,12,13},4);
    s->admit_enabled=true;
    require(a.wait().tokens==expected(1,20) && b.wait().tokens==expected(10,4),"decode-first changed outputs");
    require(s->mixed_groups[1][0].prefill_complete && s->mixed_keys[1][0].request==a.id(),"decode did not receive priority");
    require(!s->mixed_groups[2][0].prefill_complete && s->mixed_keys[2][0].request==b.id(),"aged prefill did not receive its grant");
    std::size_t last=0, chunks=0;
    for(std::size_t i=0;i<s->mixed_groups.size();++i) {
        require(s->mixed_groups[i][0].token_work==1,"decode-first exceeded quota");
        if(s->mixed_keys[i][0].request==b.id() && !s->mixed_groups[i][0].prefill_complete) {
            require(i-last<=3,"prefill starved behind decoding"); last=i; ++chunks;
        }
    }
    require(chunks==4,"long prefill was not chunked");
}
// Admission is first in, first out: a deferred head holds the requests behind it, and a score is a barrier.
void admission_fifo() {
    {
        auto s=std::make_shared<State>(); auto p=profile(1,3);
        auto e=engine(s,p);
        auto head=e->submit({89},1), a=e->submit({1},1), b=e->submit({10},1), c=e->submit({20},1);
        s->admit_enabled=true;
        s->wait_for([&]{return s->blocked_checks>=6;});
        require(s->opened==0,"a request behind a deferred head was admitted"); s->release_blocked=true;
        require(head.wait().tokens==expected(89,1),"head failed after readiness changed");
        a.wait(); b.wait(); c.wait();
        require(s->opened_keys.front().request==head.id(),"FIFO admission order changed");
    }
    auto s=std::make_shared<State>(); auto p=profile(2,2);
    auto e=engine(s,p); auto head=e->submit({89},1), score=e->submit_score({1,2,3},1), tail=e->submit({1},2);
    s->admit_enabled=true; s->wait_for([&]{return s->blocked_checks>=6;});
    require(s->opened==0 && s->score_calls==0,"admission crossed a deferred head or a score barrier");
    head.cancel(); head.wait(); score.wait(); tail.wait();
    require(s->opened_at_score==0 && s->score_calls==1,"score barrier ordering changed");
}
// Admission by priority: a lower value first, the oldest among equals; a deferred next request holds the lower ones,
// a score stays a barrier no priority crosses, and a score takes no priority.
void admission_priority() {
    const auto with=[](std::int32_t priority){ RequestOptions o; o.priority=priority; return o; };
    {
        auto s=std::make_shared<State>(); auto e=engine(s,profile(1,4));
        auto low=e->submit({1},1,with(5)), plain=e->submit({10},1), high=e->submit({20},1,with(-1)),
             later=e->submit({30},1);
        s->admit_enabled=true;
        low.wait(); plain.wait(); high.wait(); later.wait();
        std::lock_guard lock(s->mutex);
        std::vector<std::uint64_t> order;
        for(const auto& key:s->opened_keys) order.push_back(key.request);
        require(order==std::vector<std::uint64_t>({high.id(),plain.id(),later.id(),low.id()}),
                "admission did not go by priority, then arrival");
    }
    {
        auto s=std::make_shared<State>(); auto e=engine(s,profile(1,3));
        auto low=e->submit({1},1,with(5)), blocked=e->submit({89},1,with(-1));
        s->admit_enabled=true;
        s->wait_for([&]{return s->blocked_checks>=3;});
        require(s->opened==0,"a lower priority overtook a deferred request");
        s->release_blocked=true; blocked.wait(); low.wait();
        require(s->opened_keys.front().request==blocked.id(),"the deferred request lost its place");
    }
    {
        auto s=std::make_shared<State>(); auto e=engine(s,profile(1,3));
        auto low=e->submit({1},1,with(5)), score=e->submit_score({1,2,3},1), high=e->submit({20},1,with(-9));
        s->admit_enabled=true;
        low.wait(); score.wait(); high.wait();
        require(s->opened_at_score==1 && s->opened_keys.back().request==high.id(),"a priority crossed a score barrier");
        rejects([&]{e->submit_score({1,2,3},1,with(1));},"generation options");
    }
}
void many_aged_prefills() {
    auto s=std::make_shared<State>(); s->mixed=true;
    auto p=profile(4,0); p.max_batch_tokens=1; p.batch_policy=BatchPolicy::decode_first; p.prefill_starvation_steps=1;
    auto e=engine(s,p); auto decoder=e->submit({1},30);
    std::vector<Handle> prefills;
    for(int i=0;i<3;++i) prefills.push_back(e->submit(std::vector<Token>(12,10+i),1));
    s->admit_enabled=true;
    require(decoder.wait().tokens==expected(1,30),"aged prefills changed decoder output");
    for(int i=0;i<3;++i) require(prefills[i].wait().tokens==expected(10+i,1),"multiple prefills failed");
    std::size_t last_decode=0, decodes=0;
    for(std::size_t i=0;i<s->mixed_groups.size();++i)
        if(s->mixed_keys[i][0].request==decoder.id() && s->mixed_groups[i][0].prefill_complete) {
            // Other prefills eventually become decoders too; the decoder cursor
            // grants each of at most four live decoders a turn.
            require(i-last_decode<=8,"aged prefills starved the decoder"); last_decode=i; ++decodes;
        }
    require(decodes==30,"decoder did not finish");
}
// Generation outputs on both paths: decode groups and mixed execute groups. Request prompt p generates
// p.front()+1+generated+i like FixtureModel, with recomputable log-probability rows; ids 120-127 are padding. The
// first decode row of a request whose prompt starts with 50 carries `fault`.
float own_logprob(Token t) { return -0.25F-0.001F*float(t); }
TokenLogprob alternative(Token t,std::uint32_t k) { return {Token((t+Token(k))%120),-0.25F*float(k+1)-0.001F*float(t)}; }
enum class Path { decode, mixed };
struct OutputState {
    std::mutex mutex;
    Path path=Path::decode;
    std::uint32_t per_step=2;
    std::string fault;
    std::atomic<bool> admit{true};
    std::map<std::uint64_t,std::vector<Token>> committed;
    std::map<std::uint64_t,std::vector<std::uint32_t>> accepted;  // decode rows only
    std::set<std::uint64_t> cancelled;                             // requests with a cancelled commit row
    std::vector<std::size_t> open_live;
    std::vector<Finish> finishes;
    std::map<std::uint64_t,Finish> closed;                         // by request, as retired
    // Decode rows of the request whose prompt starts with `gated` wait, after its first published row, until
    // `sink_failed` is set and then pause 2 ms each, so its consumer's cancellation lands long before the budget ends.
    Token gated=-1;
    std::atomic<bool> sink_failed{false};
    int unsafe=0;
};
struct OutputSession final:Session {
    std::shared_ptr<OutputState> state;
    RequestView view;
    std::uint32_t frontier=0, staged=0, generated=0;
    bool decoding=false, faulted=false;
    std::vector<Token> tokens;
    std::vector<float> chosen;
    std::vector<TokenLogprob> top;
    OutputSession(std::shared_ptr<OutputState> s,const RequestView& v):state(std::move(s)),view(v) {}
};
struct OutputModel final:Model {
    std::shared_ptr<OutputState> state;
    Resources& resources;
    OutputModel(std::shared_ptr<OutputState> s,Resources& r):state(std::move(s)),resources(r) {}
    ModelInfo info() const override {
        ModelInfo m{"output.concurrent.fixture",128,64,8,{100},true,false,8};
        m.valid_vocabulary=120; m.token_logprobs=true; m.max_top_logprobs=4;
        m.mixed_batches=state->path!=Path::decode; m.decode_token_work=4;
        m.request_context=true; m.scoring=true; m.query_scoring=true;
        return m;
    }
    Admission admission(const RequestView&) override { return state->admit ? Admission::ready : Admission::deferred; }
    std::unique_ptr<Session> open(const RequestView& view) override {
        { std::lock_guard lock(state->mutex); state->open_live.push_back(resources.usage(Memory::host).live); }
        return std::make_unique<OutputSession>(state,view);
    }
    RowProgress row(const WorkItem& item) {
        auto& s=static_cast<OutputSession&>(*item.session);
        Progress p;
        s.tokens.clear(); s.chosen.clear(); s.top.clear();
        s.decoding=item.budget.prefill_complete;
        if(!s.decoding) {
            s.staged=s.frontier+item.budget.prefill_tokens;
            p.prompt_tokens=item.budget.prefill_tokens; p.prefill_complete=s.staged==s.view.prompt.size();
            p.token_work=item.budget.token_work ? p.prompt_tokens : 0;
            return {item.key,p};
        }
        if(s.view.prompt.front()==state->gated && s.generated) {
            for(int i=0;i<5000 && !state->sink_failed;++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        auto count=std::min(item.budget.output_tokens,state->per_step);
        if(item.budget.token_work) count=std::min(count,item.budget.token_work);
        const auto width=s.view.options->logprobs;
        for(std::uint32_t i=0;i<count;++i) {
            const auto t=s.view.prompt.front()+1+Token(s.generated+i);
            s.tokens.push_back(t);
            if(!width) continue;
            s.chosen.push_back(own_logprob(t));
            for(std::uint32_t k=0;k<*width;++k) s.top.push_back(alternative(t,k));
        }
        if(s.view.prompt.front()==50 && !s.faulted) {
            s.faulted=true;
            const auto& f=state->fault;
            if(f=="lp_nan") s.chosen[0]=std::numeric_limits<float>::quiet_NaN();
            else if(f=="lp_count") s.chosen.resize(count-1);
            else if(f=="lp_unsorted") std::swap(s.top[0].logprob,s.top[1].logprob);
            else if(f=="lp_padding") s.top[1].token=121;
            else if(f=="token_padding") s.tokens[0]=121;
        }
        p.prefill_complete=true; p.token_work=item.budget.token_work ? count : 0;
        p.logprobs=s.chosen; p.top_logprobs=s.top;
        p.tokens=s.tokens;
        return {item.key,p};
    }
    RowProgress prefill(const WorkItem& item) override { return row(item); }
    std::vector<RowProgress> decode(std::span<const WorkItem> items) override {
        std::vector<RowProgress> rows;
        for(const auto& item:items) rows.push_back(row(item));
        std::reverse(rows.begin(),rows.end()); // Returned order must not define identity.
        return rows;
    }
    std::vector<RowProgress> execute(std::span<const WorkItem> items) override { return decode(items); }
    void commit(std::span<const CommitDecision> group) override {
        std::lock_guard lock(state->mutex);
        for(const auto& d:group) {
            auto& s=static_cast<OutputSession&>(*d.session);
            if(d.key!=s.view.key || d.accepted>s.tokens.size() || (d.cancelled && (d.accepted || !d.terminal))) ++state->unsafe;
            auto& history=state->committed[d.key.request];
            history.insert(history.end(),s.tokens.begin(),s.tokens.begin()+d.accepted);
            if(s.decoding) state->accepted[d.key.request].push_back(d.accepted);
            if(d.cancelled) state->cancelled.insert(d.key.request);
            s.generated+=d.accepted; s.frontier=s.staged;
            // A physical commit may invalidate every borrowed row.
            std::fill(s.tokens.begin(),s.tokens.end(),-1); std::fill(s.chosen.begin(),s.chosen.end(),1.0F);
            std::fill(s.top.begin(),s.top.end(),TokenLogprob{-1,1.0F});
        }
    }
    void retire(RequestKey key,Session&,Finish finish) override {
        std::lock_guard lock(state->mutex);
        state->finishes.push_back(finish); state->closed[key.request]=finish;
    }
    std::vector<float> score_request(std::span<const Token> prompt,std::uint32_t first,const RequestOptions&) override {
        std::vector<float> out;
        for(std::size_t t=first;t<prompt.size();++t) out.push_back(own_logprob(prompt[t]));
        return out;
    }
    QueryScores score_queries(std::span<const Token> prompt,std::uint32_t first,const ScoreQueries& queries,const RequestOptions&) override {
        QueryScores out;
        for(std::size_t t=first;t<prompt.size();++t) {
            out.target.push_back(own_logprob(prompt[t]));
            for(std::uint32_t k=0;k<queries.per_target;++k) out.queries.push_back(-1.0F-0.125F*float(k));
            for(std::uint32_t k=0;k<queries.top_k;++k) out.top.push_back(alternative(prompt[t],k));
        }
        return out;
    }
};
std::unique_ptr<Engine> output_engine(const std::shared_ptr<OutputState>& state,std::size_t host=std::size_t(1)<<20) {
    Profile p{64,2,host,host,3,3,3000};
    if(state->path!=Path::decode) p.max_batch_tokens=8;
    return std::make_unique<Engine>(p,[state](const Profile&,Resources& resources) {
        return std::make_unique<OutputModel>(state,resources);
    });
}
void check_output_rows(const Result& r,std::uint32_t width) {
    require(r.logprobs.size()==r.tokens.size() && r.top_logprobs.size()==r.tokens.size()*width,"concurrent logprob row counts");
    for(std::size_t i=0;i<r.tokens.size();++i) {
        require(r.logprobs[i]==own_logprob(r.tokens[i]),"concurrent chosen log-probability");
        for(std::uint32_t k=0;k<width;++k) {
            const auto e=alternative(r.tokens[i],k), a=r.top_logprobs[i*width+k];
            require(a.token==e.token && a.logprob==e.logprob,"concurrent ranked alternative");
        }
    }
}
void concurrent_logprobs() {
    for(const auto path:{Path::decode,Path::mixed}) {
        auto st=std::make_shared<OutputState>(); st->path=path;
        auto e=output_engine(st);
        RequestOptions two; two.logprobs=2;
        RequestOptions own; own.logprobs=0;
        auto a=e->submit({1},7,two), b=e->submit(std::vector<Token>(5,10),5,own), c=e->submit({20},6), d=e->submit({97},8,two);
        const auto ra=a.wait(), rb=b.wait(), rc=c.wait(), rd=d.wait();
        require(ra.tokens==expected(1,7) && rb.tokens==expected(10,5) && rc.tokens==expected(20,6),"concurrent logprob outputs");
        check_output_rows(ra,2);
        require(rb.logprobs.size()==5 && rb.top_logprobs.empty() && rc.logprobs.empty() && rc.top_logprobs.empty(),"requested row widths");
        // A stop token inside a multi-token row trims the rows with the tokens.
        require(rd.tokens==expected(97,3) && rd.finish==Finish::stop,"concurrent stop trim");
        check_output_rows(rd,2);
        {
            std::lock_guard lock(st->mutex);
            require(st->committed[a.id()]==ra.tokens && st->committed[d.id()]==rd.tokens && !st->unsafe,"concurrent commit copies");
        }
        require(settled(*e),"concurrent logprob storage not released");
    }
    // Admission charges the prompt, the result, the logprob rows and the staging row.
    auto st=std::make_shared<OutputState>();
    auto e=output_engine(st);
    RequestOptions o; o.logprobs=3;
    require(e->submit({10},6,o).wait().tokens==expected(10,6),"logprob accounting request");
    std::lock_guard lock(st->mutex);
    require(st->open_live.back()==sizeof(Token)+6*sizeof(Token)+6*sizeof(float)+6*3*sizeof(TokenLogprob)+6*sizeof(Token),
            "concurrent output accounting");
}
void concurrent_logprob_faults() {
    const std::vector<std::pair<const char*,const char*>> faults{{"lp_nan","nan, infinite or positive"},{"lp_count","count mismatch"},
        {"lp_unsorted","not ranked"},{"lp_padding","valid vocabulary"},{"token_padding","generated token outside the valid vocabulary"}};
    for(const auto& [fault,message]:faults) for(const auto path:{Path::decode,Path::mixed}) {
        auto st=std::make_shared<OutputState>(); st->fault=fault; st->path=path; st->admit=false;
        auto e=output_engine(st);
        RequestOptions o; o.logprobs=2;
        // Admit both together so the faulty row meets an unfinished neighbor.
        auto good=e->submit({10},12,o), bad=e->submit({50},6,o);
        st->admit=true;
        std::vector<Token> seen;
        rejects([&]{good.wait([&](Token t){seen.push_back(t);});},message);
        rejects([&]{bad.wait();},message);
        {
            // A row contract violation fails the engine; nothing from that group is committed or published.
            std::lock_guard lock(st->mutex);
            require(seen==st->committed[good.id()] && st->committed[bad.id()].empty() && !st->unsafe,"faulty logprob group published");
        }
        rejects([&]{e->submit({20},1);},"unavailable");
    }
}
void concurrent_wait_output() {
    struct Seen { std::size_t index; Token token; std::optional<float> logprob; std::vector<TokenLogprob> top; };
    auto st=std::make_shared<OutputState>(); st->path=Path::mixed;
    auto e=output_engine(st);
    RequestOptions o; o.logprobs=2;
    auto other=e->submit({20},6,o);
    std::vector<Seen> seen;
    const auto result=e->submit({10},5,o).wait_output([&](const OutputEvent& event) {
        seen.push_back({event.index,event.token,event.logprob,{event.top_logprobs.begin(),event.top_logprobs.end()}});
    });
    require(seen.size()==5 && result.tokens==expected(10,5),"concurrent output events");
    for(std::size_t i=0;i<seen.size();++i) {
        require(seen[i].index==i && seen[i].token==result.tokens[i] && seen[i].logprob==result.logprobs[i],"concurrent event fields");
        require(seen[i].top.size()==2 && seen[i].top[0].token==result.top_logprobs[2*i].token,"concurrent event alternatives");
    }
    // A throwing sink cancels its own request (retired as cancelled, well before its 50-token budget); the neighbor
    // completes.
    st->gated=30;
    auto cancelled=e->submit({30},50,o);
    const auto id=cancelled.id();
    std::size_t delivered=0;
    rejects([&]{cancelled.wait_output([&](const OutputEvent&){++delivered; st->sink_failed=true; throw std::runtime_error("sink failure");});},
            "sink failure");
    require(other.wait().tokens==expected(20,6),"sink failure disturbed a neighbor");
    require(e->submit({40},2,o).wait().tokens==expected(40,2) && settled(*e),"sink failure poisoned the engine");
    std::lock_guard lock(st->mutex);
    require(delivered==1 && st->closed.count(id) && st->closed[id]==Finish::cancelled && st->committed[id].size()<50,
            "throwing output sink did not cancel its request");
}
}
// A request context whose destructor can be slowed. `destroyed` is set when the destructor finishes, so it shows the
// request's options were destroyed, not merely unreferenced. A slow destructor keeps a release by the worker, after
// the waiter returned, observable: the request's storage charge is released only after its options.
struct Probe final:RequestContext {
    std::shared_ptr<std::atomic<bool>> destroyed;
    std::size_t bytes;
    std::chrono::microseconds slow;
    Probe(std::shared_ptr<std::atomic<bool>> d,std::size_t b,std::chrono::microseconds s):destroyed(std::move(d)),bytes(b),slow(s) {}
    ~Probe() override {
        const auto until=std::chrono::steady_clock::now()+slow;
        while(std::chrono::steady_clock::now()<until) {}
        *destroyed=true;
    }
    std::size_t host_bytes() const noexcept override { return bytes; }
};
RequestOptions probed(const std::shared_ptr<std::atomic<bool>>& destroyed,bool slow) {
    RequestOptions o; o.context=std::make_shared<Probe>(destroyed,256,std::chrono::microseconds(slow ? 100 : 0));
    return o;
}
// Many short requests on decode and mixed groups. Waiters on their own
// threads race the worker, which completes their requests back to back; each checks its own request right after
// wait() returns, and the ledger is checked once they all returned. Then single requests, cancelled and abandoned
// handles are checked one at a time.
void concurrent_release_race() {
    for(const auto path:{Path::decode,Path::mixed}) {
        auto st=std::make_shared<OutputState>(); st->path=path;
        auto e=output_engine(st);
        for(int round=0;round<40;++round) {
            constexpr int width=3;
            std::vector<std::shared_ptr<std::atomic<bool>>> destroyed;
            std::vector<Handle> handles;
            for(int k=0;k<width;++k) {
                destroyed.push_back(std::make_shared<std::atomic<bool>>(false));
                auto o=probed(destroyed.back(),(round+k)%3==0);
                switch((round+k)%4) {
                case 0: o.logprobs=2; handles.push_back(e->submit({Token(10+10*k)},5,std::move(o))); break;
                case 1: o.stop_tokens=std::vector<Token>{13}; handles.push_back(e->submit({10},6,std::move(o))); break;
                case 2: handles.push_back(e->submit_score({1,2,3},1,std::move(o))); break;
                default: handles.push_back(e->submit_score({1,2,3,4},1,ScoreQueries{{5,6,7},1,2},std::move(o)));
                }
            }
            std::atomic<int> retained{0}, failed{0};
            std::vector<std::thread> waiters;
            for(int k=0;k<width;++k) waiters.emplace_back([&,k]{
                try { handles[k].wait(); } catch(...) { ++failed; }
                if(!*destroyed[k]) ++retained;
            });
            for(auto& waiter:waiters) waiter.join();
            require(!failed,"race request failed");
            require(!retained,"request context outlived its returned wait");
            require(settled(*e),"request charges outlived their returned waits");
        }
        for(int i=0;i<60;++i) {
            auto destroyed=std::make_shared<std::atomic<bool>>(false);
            auto o=probed(destroyed,i%3==0); o.logprobs=1;
            switch(i%3) {
            case 0: require(e->submit({20},4,std::move(o)).wait().tokens==expected(20,4),"race generation"); break;
            case 1: { auto h=e->submit({20},40,std::move(o)); h.cancel(); h.wait(); break; }
            default: { auto h=e->submit({20},40,std::move(o)); } // destroyed without wait
            }
            require(*destroyed && settled(*e),"request charges outlived its settled handle");
        }
        std::lock_guard lock(st->mutex);
        require(!st->unsafe,"race fixture lifetime or path");
    }
}
// A model that works ahead of Core: it begins its rows' next step as soon as Core says that the next group is theirs
// (Model::listen, begun), and checks that it was.
struct AheadState {
    std::mutex mutex;
    std::condition_variable cv;
    std::vector<std::vector<std::uint64_t>> groups;   // each group's requests, a prompt's as 100 more
    std::size_t begun=0, hold=0;                      // steps begun; the worker waits once it has begun the hold-th
    bool held=false, released=false;
    void wait_for(const std::function<bool()>& predicate) {
        std::unique_lock lock(mutex);
        require(cv.wait_for(lock,std::chrono::seconds(3),predicate),"fixture boundary wait expired");
    }
    void release() { std::lock_guard lock(mutex); released=true; cv.notify_all(); }
};
struct AheadSession final:Session {
    std::uint64_t request; Token token; bool begun=false; std::vector<Token> row;
    explicit AheadSession(const RequestView& view):request(view.key.request),token(view.prompt.front()) {}
};
struct AheadModel final:Model {
    std::shared_ptr<AheadState> state;
    bool mixed;
    std::function<bool()> repeats;
    std::set<std::uint64_t> pending;   // the requests whose next step is begun
    AheadModel(std::shared_ptr<AheadState> s,bool m):state(std::move(s)),mixed(m) {}
    ModelInfo info() const override {
        ModelInfo result{"independent.ahead.contract.fixture",128,64,8,{63},true,false,4,{},true};
        result.mixed_batches=mixed;
        return result;
    }
    void listen(std::function<bool()> answer) override { repeats=std::move(answer); }
    bool begun(const Session& session) const override { return static_cast<const AheadSession&>(session).begun; }
    Admission admission(const RequestView&) override { return Admission::ready; }
    std::unique_ptr<Session> open(const RequestView& view) override { return std::make_unique<AheadSession>(view); }
    std::vector<RowProgress> run(std::span<const WorkItem> items) {
        std::vector<RowProgress> rows;
        std::vector<std::uint64_t> group;
        bool goes_on=true;
        for(const auto& item:items) {
            auto& s=static_cast<AheadSession&>(*item.session);
            const bool decodes=item.budget.prefill_complete;
            goes_on=goes_on && decodes && item.budget.output_tokens>1;
            s.begun=false; s.row.clear();
            if(decodes) s.row.push_back(++s.token);
            Progress progress{item.budget.prefill_tokens,true,s.row};
            progress.token_work=1;
            rows.push_back({item.key,progress}); group.push_back(s.request+(decodes ? 0 : 100));
        }
        require(pending.empty() || pending==std::set<std::uint64_t>(group.begin(),group.end()),
                "Core's next group was not the step begun");
        pending.clear();
        const bool begins=goes_on && repeats();
        if(begins) for(const auto& item:items) {
            auto& s=static_cast<AheadSession&>(*item.session);
            s.begun=true; pending.insert(s.request);
        }
        std::unique_lock lock(state->mutex);
        state->groups.push_back(group);
        if(begins && ++state->begun==state->hold) {
            state->held=true; state->cv.notify_all();
            require(state->cv.wait_for(lock,std::chrono::seconds(3),[&]{return state->released;}),
                    "fixture work wait expired");
        }
        return rows;
    }
    RowProgress prefill(const WorkItem& item) override { return run(std::span<const WorkItem>(&item,1)).front(); }
    std::vector<RowProgress> decode(std::span<const WorkItem> items) override { return run(items); }
    std::vector<RowProgress> execute(std::span<const WorkItem> items) override { return run(items); }
    void commit(std::span<const CommitDecision>) override {}
    void retire(RequestKey key,Session&,Finish) override { pending.erase(key.request); }
};
// Core runs a step that the model has begun before anything else, and says that a group repeats only while no request
// waits, comes or goes.
void steps_begun_ahead() {
    for(const bool mixed:{false,true}) {
        const auto open=[&](const std::shared_ptr<AheadState>& s) {
            auto p=profile(2,4); if(mixed) p.max_batch_tokens=16;
            return std::make_unique<Engine>(p,[s,mixed](const Profile&,Resources&){
                return std::make_unique<AheadModel>(s,mixed);
            });
        };
        using Groups=std::vector<std::vector<std::uint64_t>>;
        {   // Alone: every step but the first is begun, none past the output limit.
            auto s=std::make_shared<AheadState>(); auto e=open(s);
            require(e->submit({1},20).wait().tokens==expected(1,20) && s->begun==19,
                    "a request alone did not run ahead");
        }
        {   // A request that comes while a step is begun: that step first, the prompt right after it.
            auto s=std::make_shared<AheadState>(); s->hold=5; auto e=open(s);
            auto a=e->submit({1},12); s->wait_for([&]{return s->held;});
            auto b=e->submit({40},3); s->release();
            require(a.wait().tokens==expected(1,12) && b.wait().tokens==expected(40,3),"an arrival changed the tokens");
            Groups start{{101},{1},{1},{1},{1},{1},{1},{102}};
            if(mixed) start.back().push_back(1);
            require(Groups(s->groups.begin(),s->groups.begin()+8)==start,
                    "a prompt did not come right after the step begun before it");
        }
        {   // A request cancelled while its step is begun: its neighbour's step goes on.
            auto s=std::make_shared<AheadState>(); s->hold=3; auto e=open(s);
            auto a=e->submit({1},30), b=e->submit({80},30); s->wait_for([&]{return s->held;});
            a.cancel(); s->release();
            require(a.wait().finish==Finish::cancelled && b.wait().tokens==expected(80,30),
                    "a cancelled neighbour changed the tokens");
            require(e->submit({80},4).wait().tokens==expected(80,4),"the engine did not serve on");
        }
        {   // Every row cancelled: the step begun is dropped.
            auto s=std::make_shared<AheadState>(); s->hold=2; auto e=open(s);
            auto a=e->submit({1},30); s->wait_for([&]{return s->held;});
            a.cancel(); s->release();
            require(a.wait().finish==Finish::cancelled && e->submit({80},4).wait().tokens==expected(80,4),
                    "a dropped step was run");
        }
    }
}
namespace {
// Requests are timed with the clock the system does not steer: its reading lies between two of that clock's own, whose
// zero is another than the steered clock's.
void unsteered_clock() {
#ifdef CLOCK_MONOTONIC_RAW
    const auto raw=[]{ std::timespec at{}; ::clock_gettime(CLOCK_MONOTONIC_RAW,&at);
                       return std::chrono::seconds(at.tv_sec)+std::chrono::nanoseconds(at.tv_nsec); };
    const auto before=raw(); const auto read=detail::Clock::now().time_since_epoch(); const auto after=raw();
    require(before<=read && read<=after,"Core's clock is not the unsteered one");
#endif
}
}
int main(int argc,char** argv) {
    try {
        const std::string only=argc>1 ? argv[1] : "";
        const std::vector<std::pair<std::string,std::function<void()>>> tests{
            {"scaled_batches",scaled_batches}, {"decode_priority",decode_priority}, {"admission_fifo",admission_fifo},
            {"admission_priority",admission_priority},
            {"many_aged_prefills",many_aged_prefills},
            {"mixed_batches",mixed_batches},
            {"padded_prefill",padded_prefill},
            {"identities_fairness_variable_rows",identities_and_fairness}, {"prefill_decode_interleave",prefill_decode_interleave},
            {"queued_cancel_overload",queued_cancel_and_limits}, {"pending_timeout",pending_timeout}, {"retained_handles",retained_handles},
            {"active_cancel_abandon",cancel_active_and_abandon},
            {"streaming_cancel",streaming_cancel}, {"admission_stop_context",admission_and_stop}, {"startup_declarations",startup_declarations},
            {"commit_failure",[]{failed_group("commit_throw","grouped commit");}}, {"stale_generation",[]{failed_group("stale","identity");}},
            {"failed_completion_waits_for_close",failed_completion_waits_for_close},
            {"duplicate_membership",[]{failed_group("duplicate","identity");}}, {"missing_membership",[]{failed_group("missing","membership");}},
            {"token_range",[]{failed_group("token_range","vocabulary");}}, {"output_budget",[]{failed_group("output_budget","progress");}},
            {"stalled_progress",[]{failed_group("stalled","progress");}}, {"prefill_shape",[]{failed_group("prefill_shape","progress");}},
            {"open_failure",[]{failed_group("open_throw","open failure");}}, {"staging_ceiling",staging_ceiling},
            {"overload_preserves_active_budget",overload_preserves_active_budget},
            {"scoring_barrier",scoring_barrier}, {"scoring_queued_cancel",[]{scoring_pending(false);}},
            {"scoring_pending_timeout",[]{scoring_pending(true);}}, {"scoring_active_cancel",scoring_active_cancel},
            {"scoring_throw",[]{scoring_failure("score_throw","scoring failure");}},
            {"scoring_count",[]{scoring_failure("score_count","finiteness");}},
            {"scoring_nan",[]{scoring_failure("score_nan","finiteness");}},
            {"scoring_capability_and_budget",scoring_capability_and_budget},
            {"logprobs",concurrent_logprobs},{"logprob_faults",concurrent_logprob_faults},
            {"wait_output",concurrent_wait_output},{"release_race",concurrent_release_race},
            {"steps_begun_ahead",steps_begun_ahead},{"unsteered_clock",unsteered_clock}};
        bool found=false;
        for(const auto& [name,run]:tests) if(only.empty() || only==name) {
            run(); found=true; std::cout<<"crit concurrent contract passed: "<<name<<std::endl;
        }
        require(found,"unknown test");
    } catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
}
