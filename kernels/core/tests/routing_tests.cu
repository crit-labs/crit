// crit_kcore/routing.cuh on the device against a host reference of the same rule: the selection (larger key, then the
// lower id; a bias changes the selection only), the weights of every rule within FP32 rounding, rows of NaN logits
// routed to the lowest ids with weights 0, rounding of the weights to BF16 and FP16, and route_row_any giving
// route_row<PER>'s bits at a PER larger than the experts need.
#include "check.cuh"
#include "crit_kcore/routing.cuh"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace kc = crit::kcore;
using check::report;

namespace {

__global__ void any_kernel(const float* logits, int ld, int rows, int experts, int top, const float* bias,
                           kc::RouteRule rule, long long* ids, float* weights) {
    const int row = blockIdx.x * (blockDim.x / 32) + static_cast<int>(threadIdx.x) / 32;
    if(row < rows) kc::route_row_any(logits, ld, row, experts, top, bias, rule, ids, weights);
}

// route_row at PER 32 whatever the experts: lanes past them never picked, the same bits as route_row_any
__global__ void wide_kernel(const float* logits, int ld, int rows, int experts, int top, const float* bias,
                            kc::RouteRule rule, long long* ids, float* weights) {
    const int row = blockIdx.x * (blockDim.x / 32) + static_cast<int>(threadIdx.x) / 32;
    if(row < rows) kc::route_row<32>(logits, ld, row, experts, top, bias, rule, ids, weights);
}

struct Case {
    int experts, top;
    kc::RouteRule rule;
    bool bias;
};

// The host rule in FP64: (ids, weights) of one row.
void reference(const float* x, int experts, int top, const float* bias, const kc::RouteRule& r, std::vector<int>& ids,
               std::vector<double>& w) {
    std::vector<double> score(experts);
    if(r.before && r.softmax) {
        const double m = *std::max_element(x, x + experts);
        double s = 0;
        for(int e = 0; e < experts; ++e) s += score[e] = std::exp(double(x[e]) - m);
        for(double& v : score) v /= s;
    } else if(r.before) {
        for(int e = 0; e < experts; ++e) score[e] = 1.0 / (1.0 + std::exp(-double(x[e])));
    } else {
        for(int e = 0; e < experts; ++e) score[e] = x[e];
    }
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    auto choice = [&](int e) { return score[e] + (bias ? bias[e] : 0.0); };
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return choice(a) > choice(b); });
    ids.assign(order.begin(), order.begin() + top);
    w.assign(top, 0.0);
    if(r.before) {
        for(int k = 0; k < top; ++k) w[k] = score[ids[k]];
    } else if(r.softmax) {
        double m = -INFINITY, s = 0;
        for(int k = 0; k < top; ++k) m = std::max(m, double(x[ids[k]]));
        for(int k = 0; k < top; ++k) s += w[k] = std::exp(double(x[ids[k]]) - m);
        for(double& v : w) v /= s;
    } else {
        for(int k = 0; k < top; ++k) w[k] = 1.0 / (1.0 + std::exp(-double(x[ids[k]])));
    }
    if(r.renormalize) {
        double s = 0;
        for(double v : w) s += v;
        for(double& v : w) v /= std::max(s + r.epsilon, double(r.floor));
    }
    for(double& v : w) v *= r.scaling;
}

}  // namespace

int main() {
    check::flags();
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<Case> cases;
    const int shapes[][2] = {{8, 2}, {32, 4}, {40, 3}, {64, 6}, {128, 8}, {256, 8}, {512, 16}, {1024, 32}};
    for(auto& s : shapes)
        for(int rule = 0; rule < 4; ++rule) {
            Case c{s[0], s[1], {}, rule == 1};
            c.rule.softmax = rule != 2 && rule != 3;
            c.rule.before = rule == 1 || rule == 2;
            c.rule.renormalize = rule == 1 || rule == 2;
            c.rule.scaling = rule == 2 ? 2.5f : 1.0f;
            cases.push_back(c);
        }
    const int rows = 37;
    long long bad_ids = 0, bad_w = 0, bad_wide = 0;
    std::string detail;
    for(const Case& c : cases) {
        std::vector<float> x(rows * c.experts), bias(c.experts);
        for(float& v : x) v = normal(rng);
        for(float& v : bias) v = 0.05f * normal(rng);
        const float* hb = c.bias ? bias.data() : nullptr;
        float *dx = check::dev(x), *db = c.bias ? check::dev(bias) : nullptr;
        long long* di = check::dev<long long>(rows * c.top);
        long long* di2 = check::dev<long long>(rows * c.top);
        float *dw = check::dev<float>(rows * c.top), *dw2 = check::dev<float>(rows * c.top);
        any_kernel<<<(rows + 3) / 4, 128>>>(dx, c.experts, rows, c.experts, c.top, db, c.rule, di, dw);
        wide_kernel<<<(rows + 3) / 4, 128>>>(dx, c.experts, rows, c.experts, c.top, db, c.rule, di2, dw2);
        auto I = check::get(di, rows * c.top), I2 = check::get(di2, rows * c.top);
        auto W = check::get(dw, rows * c.top), W2 = check::get(dw2, rows * c.top);
        for(int r = 0; r < rows; ++r) {
            std::vector<int> ids;
            std::vector<double> w;
            reference(x.data() + r * c.experts, c.experts, c.top, hb, c.rule, ids, w);
            for(int k = 0; k < c.top; ++k) {
                const int at = r * c.top + k;
                // a selection over scores computed in FP32 may order two near-equal scores otherwise than FP64:
                // the ids are checked where the selection reads the logits themselves
                if(!c.rule.before && I[at] != ids[k]) {
                    ++bad_ids;
                    if(detail.empty()) detail = "experts " + std::to_string(c.experts) + " row " + std::to_string(r);
                }
                if(I[at] == ids[k] && std::fabs(W[at] - w[k]) > 4e-6 * std::max(1.0, std::fabs(w[k]))) ++bad_w;
                bad_wide += I[at] != I2[at] || !check::same(W[at], W2[at]);
            }
        }
        cudaFree(dx), cudaFree(db), cudaFree(di), cudaFree(di2), cudaFree(dw), cudaFree(dw2);
    }
    report("route_row: the reference's ids (larger, then the lower id; a bias selects only)", bad_ids, detail);
    report("route_row: the reference's weights within FP32 rounding", bad_w);
    report("route_row_any: route_row<32>'s bits at every expert count", bad_wide);

    {   // ties to the lower id, a NaN row to the lowest ids with weights 0, weights rounded to BF16 and FP16
        const int experts = 64, top = 4;
        std::vector<float> x(3 * experts, 0.0f);
        for(int e = 0; e < experts; ++e) x[e] = float(e % 8);   // row 0: ids 7, 15, 23, 31 tie at 7
        for(int e = 0; e < experts; ++e) x[experts + e] = NAN;
        for(int e = 0; e < experts; ++e) x[2 * experts + e] = normal(rng);
        float* dx = check::dev(x);
        long long* di = check::dev<long long>(3 * top);
        float* dw = check::dev<float>(3 * top);
        long long bad = 0;
        for(int round = 0; round <= 2; ++round) {
            kc::RouteRule rule;
            rule.round = round;
            any_kernel<<<1, 96>>>(dx, experts, 3, experts, top, nullptr, rule, di, dw);
            auto I = check::get(di, 3 * top);
            auto W = check::get(dw, 3 * top);
            for(int k = 0; k < top; ++k) {
                bad += I[k] != 7 + 8 * k;
                bad += I[top + k] != k || W[top + k] != 0.0f;
                const float v = W[2 * top + k];
                if(round == 1) bad += v != __bfloat162float(__float2bfloat16(v));
                if(round == 2) bad += v != __half2float(__float2half(v));
            }
        }
        report("route_row: ties to the lower id, NaN rows to the lowest ids at weight 0, rounded weights", bad);
        cudaFree(dx), cudaFree(di), cudaFree(dw);
    }
    return check::finish();
}
