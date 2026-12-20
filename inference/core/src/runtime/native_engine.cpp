#include "crit/native_engine.h"
#include "crit/json.h"
#include "json_text.h"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace crit::core::native_api {
namespace {
thread_local std::string last;

struct Cancelled {};
struct NativeRequest {
    NativeEngine* native;
    int output;
    std::optional<std::uint32_t> logprobs;
    Handle handle;
};

void fail(const char* what) noexcept {
    try {
        last = what;
    } catch(...) {
    }
}

std::string tokens(std::span<const Token> values) {
    std::string out = "[";
    for(std::size_t i = 0; i < values.size(); ++i) out += (i ? "," : "") + std::to_string(values[i]);
    return out + "]";
}

// `base` is a JSON object; the members of the factory's object (validated) are appended to it, less the keys `base`
// holds already (detail::info_keys), so a fact never shadows Core's value.
std::string merged(std::string base, const std::function<std::string()>& extra) {
    if(!extra) return base;
    const std::string text = extra();
    const auto document = json::Document::parse(text, "engine facts");
    if(document.root().kind() != json::Kind::object) throw std::runtime_error("engine facts must be a JSON object");
    const std::string facts = detail::facts_object(document.root());
    if(facts == "{}") return base;
    base.pop_back();
    return base + "," + facts.substr(1);
}

int copy(const std::string& text, char* out, int capacity) {
    if(out && capacity > 0) {
        const auto n = std::min<std::size_t>(text.size(), std::size_t(capacity - 1));
        std::memcpy(out, text.data(), n);
        out[n] = '\0';
    }
    return int(text.size());
}

const char* finish_name(Finish finish) {
    switch(finish) {
        case Finish::length: return "length";
        case Finish::stop: return "stop";
        case Finish::cancelled: return "cancelled";
        case Finish::failed: return "failed";
        case Finish::preempted: return "preempted";
    }
    return "unknown";
}

NativeEngine& engine_of(void* handle) {
    if(!handle) throw std::invalid_argument("null engine handle");
    auto& native = *static_cast<NativeEngine*>(handle);
    if(!native.engine) throw std::logic_error("engine is closed");
    return native;
}

// Token ids are checked here: a cast alone would wrap an id past 2^31 - 1 into another, valid one.
std::vector<Token> token_array(const json::Value& value, const char* name) {
    if(value.kind() != json::Kind::array) throw std::invalid_argument(std::string(name) + " must be an array of token ids");
    std::vector<Token> out;
    for(const auto& item:value.array()) {
        const auto id = item.i64();
        if(id < 0 || id > std::numeric_limits<Token>::max())
            throw std::invalid_argument(std::string(name) + " holds a token id outside [0, 2^31)");
        out.push_back(Token(id));
    }
    return out;
}

RequestOptions request_options(const char* options_json) {
    RequestOptions options;
    if(!options_json || !*options_json) return options;
    const auto document = json::Document::parse(options_json, "generate options");
    const auto& root = document.root();
    if(root.kind() != json::Kind::object) throw std::invalid_argument("generate options must be a JSON object");
    if(const auto* stops = root.find("stop_tokens"); stops && !stops->is_null()) options.stop_tokens = token_array(*stops, "stop_tokens");
    auto& sampling = options.sampling;
    if(const auto* v = root.find("temperature"); v && !v->is_null()) sampling.temperature = v->real();
    if(const auto* v = root.find("top_p"); v && !v->is_null()) sampling.top_p = v->real();
    if(const auto* v = root.find("top_k"); v && !v->is_null()) {
        const auto k = v->u64();
        if(k > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("top_k exceeds 2^32 - 1");
        sampling.top_k = std::uint32_t(k);
    }
    if(const auto* v = root.find("min_p"); v && !v->is_null()) sampling.min_p = v->real();
    if(const auto* v = root.find("seed"); v && !v->is_null()) sampling.seed = v->u64();
    if(const auto* v = root.find("repetition_penalty"); v && !v->is_null()) sampling.repetition_penalty = v->real();
    if(const auto* v = root.find("frequency_penalty"); v && !v->is_null()) sampling.frequency_penalty = v->real();
    if(const auto* v = root.find("presence_penalty"); v && !v->is_null()) sampling.presence_penalty = v->real();
    if(const auto* v = root.find("dry_multiplier"); v && !v->is_null()) sampling.dry_multiplier = v->real();
    if(const auto* v = root.find("dry_base"); v && !v->is_null()) sampling.dry_base = v->real();
    if(const auto* v = root.find("dry_allowed_length"); v && !v->is_null()) {
        const auto n = v->u64();
        if(n > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("dry_allowed_length exceeds 2^32 - 1");
        sampling.dry_allowed_length = std::uint32_t(n);
    }
    if(const auto* v = root.find("dry_penalty_last_n"); v && !v->is_null()) sampling.dry_penalty_last_n = v->i64();
    if(const auto* v = root.find("dry_breakers"); v && !v->is_null()) sampling.dry_breakers = token_array(*v, "dry_breakers");
    if(const auto* v = root.find("logit_bias"); v && !v->is_null()) {
        for(const auto& entry:v->object()) {
            Token token = 0;
            const auto parsed = std::from_chars(entry.key.data(), entry.key.data() + entry.key.size(), token);
            if(parsed.ec != std::errc{} || parsed.ptr != entry.key.data() + entry.key.size() || token < 0)
                throw std::invalid_argument("logit_bias keys must be nonnegative token ids");
            const double bias = entry.value.real();
            if(bias < -100 || bias > 100) throw std::invalid_argument("logit_bias must be in [-100, 100]");
            sampling.logit_bias.push_back({token, float(bias)});
        }
    }
    if(const auto* v = root.find("min_tokens"); v && !v->is_null()) {
        const auto n = v->u64();
        if(n > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("min_tokens exceeds 2^32 - 1");
        sampling.min_tokens = std::uint32_t(n);
    }
    if(const auto* v = root.find("replay"); v && !v->is_null()) {
        auto replay = std::make_shared<ReplayContinuation>();
        replay->tokens = token_array(*v, "replay");
        options.context = std::move(replay);
    }
    if(const auto* v = root.find("decode_via_prompt"); v && !v->is_null()) options.decode_via_prompt = v->boolean();
    if(const auto* v = root.find("priority"); v && !v->is_null()) {
        const auto priority = v->i64();
        if(priority < std::numeric_limits<std::int32_t>::min() || priority > std::numeric_limits<std::int32_t>::max())
            throw std::invalid_argument("priority is a 32-bit signed integer");
        options.priority = std::int32_t(priority);
    }
    const auto* plain = root.find("plain");
    const bool is_plain = plain && !plain->is_null() && plain->boolean();
    const auto* constrained = root.find("constrained");
    const bool is_constrained = constrained && !constrained->is_null() && constrained->boolean();
    if(const auto* v = root.find("attachment"); v && !v->is_null()) {
        if(options.context) throw std::invalid_argument("an attachment and replay exclude each other");
        auto attachment = std::make_shared<HostAttachment>();
        attachment->attachment = v->u64();
        if(!attachment->attachment) throw std::invalid_argument("attachment must be a positive id");
        attachment->constrained = is_constrained;
        attachment->plain = is_plain;
        options.context = std::move(attachment);
    } else if(is_constrained) {
        throw std::invalid_argument("constrained needs the attachment holding its constraint");
    } else if(is_plain) {
        if(options.context) throw std::invalid_argument("plain and replay exclude each other");
        options.context = std::make_shared<PlainDecoding>();
    }
    if(const auto* v = root.find("logprobs"); v && !v->is_null()) {
        const auto alternatives = v->u64();
        if(alternatives > top_logprobs_limit) throw std::invalid_argument("logprobs exceeds top_logprobs_limit");
        options.logprobs = std::uint32_t(alternatives);
    }
    return options;
}

// One waiter's result: tokens into `out` (up to the request's output count), the result JSON (finish, Core's timing
// and the factory's facts) into `result`. `wait(request, keep)` waits on the handle, passing each token to keep().
template<class Wait>
int settle(void* handle, std::int32_t* out, char* result, int capacity, Wait&& wait) noexcept {
    try {
        if(!handle || !out) throw std::invalid_argument("wait needs a request and output buffer");
        auto& pending = *static_cast<NativeRequest*>(handle);
        auto& native = *pending.native;
        int written = 0;
        Result r;
        try {
            r = wait(pending, [&](Token token) {
                if(written < pending.output) out[written++] = token;
            });
        } catch(const Cancelled&) {
            return -2;
        }
        const auto ms = [](std::uint64_t ns) { return detail::real(double(ns) / 1e6); };
        const auto& t = r.timing;
        std::string text = std::string("{\"finish\":\"") + finish_name(r.finish) + "\",\"timing\":{\"queued_ms\":" + ms(t.queued_ns) +
                           ",\"prefill_ms\":" + ms(t.prefill_ns) + ",\"first_token_ms\":" + ms(t.first_token_ns) +
                           ",\"decode_ms\":" + ms(t.decode_ns) + ",\"total_ms\":" + ms(t.total_ns) +
                           ",\"prefill_tokens\":" + std::to_string(t.prefill_tokens) +
                           ",\"reused_prompt_tokens\":" + std::to_string(t.reused_prompt_tokens) +
                           ",\"decode_steps\":" + std::to_string(t.decode_steps) +
                           ",\"preemptions\":" + std::to_string(t.preemptions) + "}}";
        if(r.finish == Finish::cancelled) return -2;
        text = merged(std::move(text), native.request);
        if(native.result) text = merged(std::move(text), [&] { return native.result(r); });
        copy(text, result, capacity);
        return written;
    } catch(const std::exception& error) {
        fail(error.what());
    } catch(...) {
        fail("unknown generation failure");
    }
    return -1;
}
}  // namespace

namespace {
std::unique_ptr<NativeEngine> checked(NativeEngine built) {
    auto native = std::make_unique<NativeEngine>(std::move(built));
    if(!native->engine) throw std::runtime_error("the engine factory returned no engine");
    if(native->concurrent_requests && native->request)
        throw std::invalid_argument("concurrent native engines require request-owned result facts");
    return native;
}
}  // namespace

void* open_bound(BoundFactory factory, const void* context, const char* configuration_json) noexcept {
    try {
        auto native = checked(factory(configuration_json ? configuration_json : "{}", context));
        native->retain_owner();
        return native.release();
    } catch(const std::exception& error) {
        fail(error.what());
    } catch(...) {
        fail("unknown engine factory failure");
    }
    return nullptr;
}

void close(void* handle) noexcept {
    if(!handle) return;
    auto* native = static_cast<NativeEngine*>(handle);
    // The engine retires first; its owner (backend, borrowed resources) after it.
    native->engine.reset();
    native->info = nullptr;
    native->request = nullptr;
    delete native;
}

int info(void* handle, char* out, int capacity) noexcept {
    try {
        auto& native = engine_of(handle);
        const ModelInfo i = native.engine->info();
        std::string text = "{\"implementation\":" + detail::quoted(i.implementation) +
                           ",\"vocabulary\":" + std::to_string(i.vocabulary) +
                           ",\"valid_vocabulary\":" + std::to_string(i.valid_vocabulary ? i.valid_vocabulary : i.vocabulary) +
                           ",\"context\":" + std::to_string(i.context) + ",\"prefill_chunk\":" + std::to_string(i.prefill_chunk) +
                           ",\"stop_tokens\":" + tokens(i.stop_tokens) + ",\"generation\":" + (i.generation ? "true" : "false") +
                           ",\"scoring\":" + (i.scoring ? "true" : "false") + ",\"query_scoring\":" + (i.query_scoring ? "true" : "false") +
                           ",\"request_context\":" + (i.request_context ? "true" : "false") +
                           ",\"token_logprobs\":" + (i.token_logprobs ? "true" : "false") +
                           ",\"max_top_logprobs\":" + std::to_string(i.max_top_logprobs) +
                           ",\"max_concurrency\":" + std::to_string(i.max_concurrency) + ",\"score_paths\":[";
        for(std::size_t p = 0; p < i.score_paths.size(); ++p) text += (p ? "," : "") + detail::quoted(i.score_paths[p]);
        const auto& s = i.sampling;
        text += std::string("],\"sampling\":{\"temperature\":") + (s.temperature ? "true" : "false") + ",\"top_p\":" + (s.top_p ? "true" : "false") +
                ",\"top_k\":" + (s.top_k ? "true" : "false") + ",\"seed\":" + (s.seed ? "true" : "false") +
                ",\"min_p\":" + (s.min_p ? "true" : "false") +
                ",\"penalties\":" + (s.penalties ? "true" : "false") +
                ",\"logit_bias\":" + (s.logit_bias ? "true" : "false") +
                ",\"min_tokens\":" + (s.min_tokens ? "true" : "false") +
                ",\"dry\":" + (s.dry ? "true" : "false") + "}}";
        text = merged(std::move(text), native.info);
        const auto profile = native.engine->profile();
        text.pop_back();
        text += ",\"request_handles\":true,\"max_concurrent_requests\":" +
                std::to_string(native.concurrent_requests ? profile.max_concurrency + profile.max_pending : 1) + "}";
        return copy(text, out, capacity);
    } catch(const std::exception& error) {
        fail(error.what());
    } catch(...) {
        fail("unknown engine info failure");
    }
    return -1;
}

void* request_open(void* handle, const std::int32_t* prompt, int count, int output_tokens,
                   const char* options_json) noexcept {
    try {
        auto& native = engine_of(handle);
        if(!prompt || count <= 0 || output_tokens <= 0)
            throw std::invalid_argument("generate needs a prompt and an output count");
        auto request = std::make_unique<NativeRequest>();
        request->native = &native;
        request->output = output_tokens;
        auto options = request_options(options_json);
        request->logprobs = options.logprobs;
        request->handle = native.engine->submit(std::vector<Token>(prompt, prompt + count),
                                                std::uint32_t(output_tokens), std::move(options));
        return request.release();
    } catch(const std::exception& error) { fail(error.what()); }
    catch(...) { fail("unknown request submission failure"); }
    return nullptr;
}
void request_cancel(void* request) noexcept {
    if(request) static_cast<NativeRequest*>(request)->handle.cancel();
}
void request_close(void* request) noexcept { delete static_cast<NativeRequest*>(request); }

int request_wait(void* handle, TokenCallback callback, void* user, std::int32_t* out,
                 char* result, int capacity) noexcept {
    return settle(handle, out, result, capacity, [&](NativeRequest& request, auto&& keep) {
        if(!callback) {
            // Nobody listens: the waiter sleeps until the request ends and takes its tokens then, instead of waking
            // for each token the engine publishes.
            auto r = request.handle.wait();
            for(const auto token:r.tokens) keep(token);
            return r;
        }
        // The tokens a step published reach the callback together.
        return request.handle.wait_tokens([&](std::span<const Token> tokens) {
            for(const auto token:tokens) keep(token);
            if(callback(user, tokens.data(), int(tokens.size()))) throw Cancelled{};
        });
    });
}

int request_wait_output(void* handle, OutputCallback callback, void* user, std::int32_t* out,
                        char* result, int capacity) noexcept {
    return settle(handle, out, result, capacity, [&](NativeRequest& request, auto&& keep) {
        if(!request.logprobs) throw std::invalid_argument("request_wait_output needs a request opened with logprobs");
        // The alternatives as two arrays, so the callback needs no struct layout.
        std::vector<std::int32_t> top_ids;
        std::vector<float> top_values;
        top_ids.reserve(*request.logprobs);
        top_values.reserve(*request.logprobs);
        return request.handle.wait_output([&](const OutputEvent& event) {
            keep(event.token);
            top_ids.clear();
            top_values.clear();
            for(const auto& alternative:event.top_logprobs) {
                top_ids.push_back(alternative.token);
                top_values.push_back(alternative.logprob);
            }
            if(callback && callback(user, event.token, event.logprob.value_or(0.F), top_ids.data(), top_values.data(),
                                    int(top_ids.size())))
                throw Cancelled{};
        });
    });
}

int generate(void* engine, const std::int32_t* prompt, int count, int output_tokens, const char* options_json,
             TokenCallback callback, void* user, std::int32_t* out, char* result, int capacity) noexcept {
    auto* request = request_open(engine, prompt, count, output_tokens, options_json);
    if(!request) return -1;
    const int code = request_wait(request, callback, user, out, result, capacity);
    request_close(request);
    return code;
}

int score(void* handle, const std::int32_t* ids, int count, int first_target, const char* path,
          const std::int32_t* queries, int per_target, int top_k, float* target, float* query, std::int32_t* argmax,
          int* has_argmax, std::int32_t* top_tokens, float* top_logprobs) noexcept {
    try {
        auto& native = engine_of(handle);
        if(!ids || count <= 0 || first_target < 0 || first_target >= count || !target || per_target < 0 || top_k < 0 ||
           (per_target && (!queries || !query)) || (top_k && (!top_tokens || !top_logprobs)))
            throw std::invalid_argument("score needs ids, a first target inside them and the buffers it asks for");
        const auto targets = std::size_t(count - first_target);
        std::vector<Token> sequence(ids, ids + count);
        Handle request;
        // Query scoring also returns the argmax, so engines that support it take that path even without queries.
        if(per_target > 0 || top_k > 0 || (path && *path) || native.engine->info().query_scoring) {
            ScoreQueries q;
            q.per_target = std::uint32_t(per_target);
            if(per_target) q.ids.assign(queries, queries + targets * std::size_t(per_target));
            q.top_k = std::uint32_t(top_k);
            q.path = path ? path : "";
            request = native.engine->submit_score(std::move(sequence), std::uint32_t(first_target), std::move(q));
        } else {
            request = native.engine->submit_score(std::move(sequence), std::uint32_t(first_target));
        }
        const Result r = request.wait();
        if(r.scores.size() != targets || r.top_logprobs.size() != targets * std::size_t(top_k))
            throw std::runtime_error("engine returned the wrong number of target scores or alternatives");
        std::copy(r.scores.begin(), r.scores.end(), target);
        if(per_target) std::copy(r.query_scores.begin(), r.query_scores.end(), query);
        const bool argmaxed = r.argmax.size() == targets;
        if(argmaxed && argmax) std::copy(r.argmax.begin(), r.argmax.end(), argmax);
        if(has_argmax) *has_argmax = argmaxed ? 1 : 0;
        for(std::size_t i = 0; i < r.top_logprobs.size(); ++i) {
            top_tokens[i] = std::int32_t(r.top_logprobs[i].token);
            top_logprobs[i] = r.top_logprobs[i].logprob;
        }
        return 0;
    } catch(const std::exception& error) {
        fail(error.what());
    } catch(...) {
        fail("unknown scoring failure");
    }
    return -1;
}

const char* last_error() noexcept { return last.c_str(); }
}  // namespace crit::core::native_api
