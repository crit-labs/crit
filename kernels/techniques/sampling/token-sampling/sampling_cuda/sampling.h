// Token selection on the device after the head: greedy, or Core's sampling law over the
// full vocabulary. Draws are Core's counter-based uniform (crit/sampling.h), so the device
// follows Core's sampling rules (inference/core/src/sampling/README.md) and draw for the same row, parameters and
// history. Rules are held in double and processing runs in IEEE double, as the rules state. Speculative verification uses the same law per column.
//
// Every row picks its path on the device, so one captured launch serves every request:
//   * the fast path, greedy rows and 1 <= top_k <= kMaxTopK: ceil(vocab / 4096) stage blocks per
//     row keep each block's best top_k + 1 processed candidates, one law block per row merges
//     them and runs Core's steps 7 to 12 in FP64 in Core's summation order (verify rule
//     included): Core's law and draw, up to the last bit of exp;
//   * open rows, temperature > 0 without a top_k filter (top_k 0, or at least the
//     vocabulary): the same kernels with the exact top 65 and the whole row's weight
//     (FP32 exps, FP64 sums) settle the row when top_p or min_p closes the kept set within the
//     top 64, or, with no filter at all, when the draw lands among them (a draw within ~1e-7
//     of a boundary may then differ from Core);
//   * every other row (kMaxTopK < top_k < vocab, open rows reaching past the top 64):
//     the one-block full-vocabulary law with FP32 values and weights (a draw within ~1e-5 of
//     a cumulative boundary can pick a neighbouring token).
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace crit::core { enum class DrawPurpose : std::uint32_t; }

namespace crit::techniques::token_sampling {

constexpr int kMaxTopK = 64;     // the fast path serves greedy rows and 1 <= top_k <= kMaxTopK

// Device-resident; one per sequence. position advances by one per selected token.
struct Params {
    double temperature = 0.;    // <= 0 selects greedily
    double top_p = 1.;          // in (0, 1]
    int top_k = 0;              // 0 = no top-k filter (the full vocabulary)
    std::uint32_t stream = 0;   // Core's draw stream, e.g. the choice index
    std::uint64_t seed = 0;
    std::uint64_t position = 0; // Core's draw position: committed outputs before this selection
};

// Row r = logits + r * ld (vocab valid entries) -> out[r] with params[r]. Candidates rank by
// (value descending, index ascending), so greedy selection returns the lowest index among tied
// maxima. A sampled token uses u = crit::core::uniform(seed, position, stream, DrawPurpose::sample)
// under Core's steps 8 to 12 (no processing, no min_p: use Request rows for those), on the paths
// above. out[r] is -1 when no logit is selectable (all -inf); each position advances by one.
// Scratch: select_scratch_bytes(vocab, rows) bytes, 8-byte aligned (cudaMalloc's alignment).
std::size_t select_scratch_bytes(int vocab, int rows) noexcept;
cudaError_t enqueue_select(const float* logits, int ld, int rows, int vocab, Params* params, void* scratch,
                           std::int32_t* out, cudaStream_t stream);

// Structured output on the device: sets logits[r * stride + t] to -inf wherever bit t % 32 of word
// mask[r * mask_stride + t / 32] is clear (crit::core::TokenMatcher::allowed_bits), for `rows` rows of `vocab` logits.
// Selection on the masked row then follows Core's constrained Sampler (AllowedTokens), ties to the lowest allowed id.
// mask_stride >= (vocab + 31) / 32 words; stride >= vocab.
cudaError_t enqueue_mask(float* logits, int vocab, int stride, const std::uint32_t* mask, int mask_stride, int rows,
                         cudaStream_t stream);

// ---- Core's whole law on the device -------------------------------------------------------------
// Device-resident, one per sequence: a request's resolved rules, in double. Steps 2 to 5 and 7 to 12 of
// Core's sampling rules (inference/core/src/sampling/README.md) run on the device; a constraint's mask is Rows::allowed.
// Pointers are device memory owned by the engine and borrowed by every launch.
struct Request {
    double temperature = 0.;            // <= 0 greedy (lowest id on ties)
    double top_p = 1.;                  // (0, 1]
    double min_p = 0.;                  // [0, 1]; keeps weights >= min_p relative to the top weight
    std::int32_t top_k = 0;             // 0 or >= the selectable count: no top-k filter
    double repetition = 1.;             // > 0; 1 disables
    double frequency = 0., presence = 0.;
    std::uint32_t min_tokens = 0;       // suppress_ids are banned while position + column < min_tokens
    std::uint32_t stream = 0;
    std::uint64_t seed = 0;
    std::uint64_t position = 0;         // committed outputs: Core's outputs(), the draw position of column 0
    const std::int32_t* bias_ids = nullptr;   // ascending unique ids (merge duplicates on the host)
    const float* bias_values = nullptr;       // added to the logit; -inf bans the token
    std::uint32_t bias_count = 0;
    const std::int32_t* suppress_ids = nullptr;  // Core's suppress_until_min; ids outside the vocabulary are ignored
    std::uint32_t suppress_count = 0;
    std::int32_t* counts = nullptr;           // [vocab] committed output counts n(t); null counts nothing
    const std::uint8_t* prompt_seen = nullptr; // [vocab] nonzero for prompt tokens the repetition penalty counts
    std::uint32_t draw = 0;                   // 0: Core's inverse-CDF walk; 1: the exponential race (race_uniform),
                                              // every draw of the row whatever its purpose
    // DRY (Core's rules, inference/core/src/sampling/README.md#dry) over the last dry_window tokens of the sequence
    // (the history ring, then the column's staged tokens); dry_multiplier 0 or dry_window 0 is off. A request whose
    // dry_penalty_last_n is -1 takes the whole history: dry_window = history_capacity, sized to the context. Rows
    // that apply it need Rows::dry scratch.
    double dry_multiplier = 0., dry_base = 1.75;
    std::uint32_t dry_allowed = 2;            // >= 1
    std::uint32_t dry_window = 0;             // <= history_capacity and Rows::dry_window
    const std::uint32_t* dry_breakers = nullptr;  // [ceil(vocab / 32)] bit t % 32 of word t / 32: token t breaks a match
    // The sequence: the prompt, then the committed outputs, token i at history[i % history_capacity]. The engine
    // writes the prompt (its last history_capacity tokens) and history_count; enqueue_commit appends outputs.
    std::int32_t* history = nullptr;
    std::uint32_t history_capacity = 0;
    std::uint64_t history_count = 0;
};

// Logit rows of one or more requests, `columns` per request: row (r, c) starts at
// logits + (r * columns + c) * stride and holds `vocab` valid entries. Column c counts
// staged[r * staged_stride + i] for i < staged_base + c as provisional outputs (verify drafts,
// or the drafts before a draft step) and draws at request[r].position + position_base + c.
// With `tree` set, columns are the nodes of a token tree instead: column c's prefix is its
// root-to-node path (bit j of tree[r * columns + c] set for each node j on it, c included), it
// stages tree_tokens[r * columns + j] for every set bit j >= 1 (node 0, the root, is committed)
// and draws at position + position_base + depth, depth = popcount - 1.
struct Rows {
    const float* logits = nullptr;
    std::uint32_t stride = 0, vocab = 0;
    std::uint32_t requests = 1, columns = 1;
    const Request* request = nullptr;         // [requests]
    const std::int32_t* staged = nullptr;     // [requests][staged_stride]; may be null with staged_base 0 and no verify
    std::uint32_t staged_stride = 0, staged_base = 0;
    std::uint32_t position_base = 0;
    float* scratch = nullptr;                 // scratch_floats(vocab, requests * columns), 8-byte aligned
    const std::uint64_t* tree = nullptr;      // [requests][columns] path masks, columns <= 64; overrides staged
    const std::int32_t* tree_tokens = nullptr; // [requests][columns] node tokens
    // [requests][columns], may be null: nonzero where min_tokens suppression yields for the row, the
    // rule of step 3 for the row's constraint (a mask that allows only suppressed tokens, such as stops).
    const std::uint8_t* yield = nullptr;
    // [requests][allowed_stride], may be null: each request's constraint as a bitmask over the vocabulary
    // (crit::core::TokenMatcher::allowed_bits: bit t % 32 of word t / 32). Every law and log-probability of its rows
    // reads a token whose bit is clear as -inf; an unconstrained request's words have every bit set.
    const std::uint32_t* allowed = nullptr;
    std::uint32_t allowed_stride = 0;         // >= (vocab + 31) / 32 words
    // DRY's per-row tables, dry_scratch_bytes(dry_window, requests * columns) bytes, 8-byte aligned; null: no row
    // applies DRY (its Request's dry rules are ignored). dry_window: the largest Request::dry_window of these rows.
    void* dry = nullptr;
    std::uint32_t dry_window = 0;
};
// The scratch of DRY's per-row match tables for windows of up to `window` tokens: a hash table of at least twice
// the window's slots per row (each token that a match ends before, with its longest match and penalty).
std::size_t dry_scratch_bytes(std::uint32_t window, std::uint32_t rows) noexcept;
// The full law's processed rows (vocab floats per row), the fast path's candidate lists and results, and the spread
// full law's per-row barrier counters and reduction slots.
std::size_t scratch_floats(std::uint32_t vocab, std::uint32_t rows) noexcept;

// A row's law as its kept (token, probability) pairs in rank order, what the row's draw chose from
// (Core's distribution(), exponentiated), ids unique: the sparse q of a sampled draft. count -1: no
// sparse form (the row took the full-vocabulary law, or keeps more than kMaxTopK tokens; its dense row,
// when asked for, is in `probabilities`); 0: nothing selectable; a greedy row: one entry, 1.
struct SparseLaw {
    std::int32_t count = 0;
    std::int32_t ids[kMaxTopK] = {};
    float probabilities[kMaxTopK] = {};
};

// One draw per row from its law with Core's uniform at the row's position and `purpose`
// (sample for output tokens, draft for a drafter's own draws). out[r * columns + c] gets the token,
// or -1 when processing leaves no selectable token. With `probabilities` non-null, row (r, c) of
// [requests][columns][vocab] receives the law as dense FP32 probabilities (zero outside the kept set);
// with `sparse` non-null, sparse[r * columns + c] receives it as kept pairs: either is the q a sampled
// draft passes to enqueue_verify.
// Generation log-probabilities (Core's TokenLogprob over the raw rows as passed): per row the chosen token's log-probability and the n (0..kMaxTopK) best alternatives,
// ranked by log-probability descending then id ascending (-1 and -inf past a row's entries). Off when
// chosen and top_ids are null. The exps are FP32 with FP64 sums, so values agree with Core's double
// accumulation to ~1e-6 and the rankings are Core's, ties at the boundary included. Rows masked by Rows::allowed or
// enqueue_mask report over the masked row (Core's constrained Sampler reports over the unmasked one).
struct Logprobs {
    std::uint32_t n = 0;
    float* chosen = nullptr;           // [rows]; -inf when the row selected nothing
    std::int32_t* top_ids = nullptr;   // [rows][n]
    float* top_logprobs = nullptr;     // [rows][n]
};

cudaError_t enqueue_sample(const Rows&, crit::core::DrawPurpose purpose, std::int32_t* out, float* probabilities,
                           cudaStream_t stream);
// With logprobs, row (r, c) also reports its token's log-probability and alternatives.
cudaError_t enqueue_sample(const Rows&, crit::core::DrawPurpose purpose, std::int32_t* out, float* probabilities,
                           SparseLaw* sparse, const Logprobs& logprobs, cudaStream_t stream);

// Speculative verification, per request and column, writing predictions the device greedy accept
// kernel consumes unchanged (it emits drafts while drafts[c] == predictions[c], then the first
// differing prediction):
//   greedy drafts (draft_probabilities null): every column writes the target's own draw from p_c with
//                  u_sample. A draft is accepted exactly when it equals that draw: probability p_c(d),
//                  the rejection rule for a one-hot q, and the emitted text equals plain sampled
//                  decoding token for token for the same seed when the verify logits equal one-token
//                  steps (column-invariant kernels);
//   sampled drafts: column c < K accepts draft d with u_accept * q_c(d) < p_c(d) (Leviathan et al.) and
//                  writes d, otherwise a draw from max(p_c - q_c, 0) with u_residual; column K writes
//                  the bonus from p_K with u_sample. q_c is draft_laws[r * K + c] when its count is
//                  positive, else the dense draft_probabilities row when given; a draft without either
//                  (count -1 and no dense rows) takes the target's own draw, the greedy-draft rule,
//                  which keeps the law at a lower acceptance;
//   a draft its law gives no mass (q_c(d) = 0 in its sparse or dense law: no draft was drawn from that law): the
//                  target's own draw, as for greedy drafts;
//   a cut column (draft id outside [0, vocab), e.g. a drafter's confidence cut writing -1, or an empty
//                  sparse law): verified against p_c alone, the target's own draw with u_sample like the
//                  bonus column, whatever its q holds, so a round whose drafter stopped after j drafts
//                  emits what a width-j round would.
// rows.columns is K + 1 target columns; column c's law stages drafts[0, c) unless rows.staged is set.
// Draws use Core's uniform at request.position + position_base + c, so an emitted token at output
// position n depends only on draws at n and the round output is a sample of the target law whatever
// the drafts were. Temperature 0 writes each column's argmax, the greedy rule. Token trees with greedy
// drafts need no verify call: enqueue_sample over the nodes (Rows::tree) writes each node's draw.
// How enqueue_verify decides which drafts stand. token: each column with the rejection rule above. block: block
// verification (Sun et al., arXiv 2403.10444; mtp-decode's block_verify): the standing count is the largest i whose
// Bernoulli(h_i) succeeds, scanned from the round's width down, with h from the drafts' cumulative ratios and each
// column's residual mass; the next token is the bonus (the token rule's column D prediction) or a draw from
// max(w_tau p - q, 0). Its acceptance draws are uniform(seed, (round position << 7) | i, stream, block), fresh per
// round; the drafter's draws must be fresh per round too (block_draft_purpose), since a later round revisits
// uncommitted positions. A request whose columns lack a sparse kept law (a full-vocabulary law) keeps the token
// rule's predictions, as does temperature 0. predictions then hold drafts[0, tau) and the next token at tau.
enum class VerifyRule : std::uint32_t { token = 0, block = 1 };
// The purpose a drafter samples a block-verified round's drafts with: unique per round position, so a position a
// later round revisits gets a fresh draft draw.
constexpr crit::core::DrawPurpose block_draft_purpose(std::uint64_t round_position) noexcept {
    return static_cast<crit::core::DrawPurpose>(0x80000000u | static_cast<std::uint32_t>(round_position & 0x7fffffffu));
}
struct Verify {
    Rows target;
    const std::int32_t* drafts = nullptr;              // [requests][K]
    const float* draft_probabilities = nullptr;        // [requests][K][vocab] dense laws the drafts were drawn from
    const SparseLaw* draft_laws = nullptr;             // [requests][K] sparse laws (enqueue_sample's `sparse`); both null: greedy drafts
    std::int32_t* predictions = nullptr;               // [requests][K + 1]
    Logprobs logprobs = {};                            // row (r, c): its prediction's log-probability and alternatives
    VerifyRule rule = VerifyRule::token;
};
cudaError_t enqueue_verify(const Verify&, cudaStream_t stream);

// Log-probabilities of raw logit rows on the device (Core's log_softmax / top_logprobs over row
// r = logits + r * ld, vocab entries): chosen_logprob[r] for token chosen[r] (-inf outside [0, vocab)), and
// the n (0..kMaxTopK, <= vocab) best alternatives of each row as Logprobs ranks them. chosen and
// chosen_logprob may be null; top_ids and top_logprobs may be null when n is 0. Scratch:
// logprob_scratch_bytes(vocab, rows, n) bytes, 8-byte aligned.
std::size_t logprob_scratch_bytes(int vocab, int rows, int n) noexcept;
cudaError_t enqueue_logprobs(const float* logits, int ld, int rows, int vocab, const std::int32_t* chosen, int n,
                             float* chosen_logprob, std::int32_t* top_ids, float* top_logprobs, void* scratch,
                             cudaStream_t stream);
// The same over rows that are log-probabilities already (row r = logprobs + r * ld, computed elsewhere: a torch
// engine's FP32 log_softmax, the arithmetic of its step and score paths): chosen_logprob[r] is the row's value at
// chosen[r] (-inf outside [0, vocab)) and the alternatives are the row's own values ranked as Logprobs ranks them,
// each as given (nothing renormalized), so a round reports the bits a step reports for the same rows. Same scratch.
cudaError_t enqueue_ranked_logprobs(const float* logprobs, int ld, int rows, int vocab, const std::int32_t* chosen,
                                    int n, float* chosen_logprob, std::int32_t* top_ids, float* top_logprobs,
                                    void* scratch, cudaStream_t stream);

// The laws of whole rows of a head's raw outputs, for a rule that reads every probability (a denoised canvas). Row r's
// values are x = logits[r * ld + t] (FP32, or BF16 with half) through the family's cap where cap > 0 (cap * tanh(x /
// cap)), over the temperature *heat (device, > 0). heated [rows][vocab] FP32 takes them, best [rows] the id of the
// largest (the lower id on a tie), entropy [rows] the law's entropy in nats, weights [rows][vocab] BF16 each token's
// probability over the largest one's, exp(x - max), and total [rows] the weights' sum, so a law is weights / total: a
// caller that multiplies rows by the laws divides the products once instead of every probability. Sums are FP32 a
// thread and FP64 past it, grouped by the row alone (row-exact). weights may be null. Scratch: law_scratch_bytes(vocab,
// rows) bytes, 8-byte aligned.
struct Laws {
    const void* logits = nullptr;
    bool half = false;
    std::uint32_t ld = 0, rows = 0, vocab = 0;
    float cap = 0.f;
    const float* heat = nullptr;
    float* heated = nullptr;           // [rows][vocab]
    std::int64_t* best = nullptr;
    float* entropy = nullptr;
    void* weights = nullptr;           // [rows][weights_ld] BF16
    std::uint32_t weights_ld = 0;
    float* total = nullptr;
    void* scratch = nullptr;
};
std::size_t law_scratch_bytes(std::uint32_t vocab, std::uint32_t rows) noexcept;
cudaError_t enqueue_laws(const Laws&, cudaStream_t stream);

// After publication: add tokens[r * token_stride + i] for i < n to request r's counts and history and advance its
// position by n, where n = emitted ? emitted[r * emitted_stride] : 1. In a device speculative round
// pass the packed result's tokens and control[commit_tokens] (the emitted count after any truncation,
// 0 after a seed round) as the first Forward kernel, so the history follows Core's count before any
// law of the next round reads it.
cudaError_t enqueue_commit(Request* requests, std::uint32_t count, std::uint32_t vocab, const std::int32_t* tokens,
                           std::uint32_t token_stride, const std::int32_t* emitted, std::uint32_t emitted_stride,
                           cudaStream_t stream);

} // namespace crit::techniques::token_sampling
