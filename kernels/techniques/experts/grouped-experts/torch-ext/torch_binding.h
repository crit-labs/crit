#pragma once

#include <optional>
#include <vector>

#include "crit_kcore/torch.cuh"

// ids [routes] (int64 or int32), slots [experts] int32 or empty; the items int32: item_slot [capacity], item_routes
// [capacity][width] (width 8, 32 or 64), item_count [1]. plan takes up to 1024 routes, sorted_plan any number
// over up to 1024 experts (counts int32 [routes / 512, rounded up, + 1][experts], scratch); items the rest, from a stable
// sort (order int64 [routes]; counts, starts and item_end int32 [experts]).
void plan(const torch::Tensor& ids, const std::optional<torch::Tensor>& slots, int64_t experts, torch::Tensor& item_slot,
          torch::Tensor& item_routes, torch::Tensor& item_count);
void sorted_plan(const torch::Tensor& ids, const std::optional<torch::Tensor>& slots, int64_t experts,
                 torch::Tensor& counts, torch::Tensor& item_slot, torch::Tensor& item_routes, torch::Tensor& item_count);
void items(const torch::Tensor& order, const torch::Tensor& counts, const torch::Tensor& starts,
           const torch::Tensor& item_end, const std::optional<torch::Tensor>& slots, int64_t experts,
           torch::Tensor& item_slot, torch::Tensor& item_routes, torch::Tensor& item_count);
// x [tokens][hidden] BF16, store uint8 [slots][bundle bytes] -> h [routes][inter] BF16. tokens: the call's token
// count, which picks the tuned configuration (0: the defaults).
void gate_up(const torch::Tensor& x, int64_t top, const torch::Tensor& store, c10::ArrayRef<int64_t> layout,
             bool a4, const torch::Tensor& item_slot, const torch::Tensor& item_routes, const torch::Tensor& item_count,
             torch::Tensor& h, int64_t tokens);
// h [routes][inter] BF16 -> y [routes][hidden] FP32, unweighted.
void down(const torch::Tensor& h, const torch::Tensor& store, c10::ArrayRef<int64_t> layout, bool a4,
          const torch::Tensor& item_slot, const torch::Tensor& item_routes, const torch::Tensor& item_count,
          torch::Tensor& y, int64_t tokens);
// y [routes][hidden] FP32, ids and weights [tokens][top] -> out [tokens][hidden] FP32 in route order.
void combine(const torch::Tensor& y, const torch::Tensor& ids, const torch::Tensor& weights,
             const std::optional<torch::Tensor>& slots, int64_t experts, bool skip_negative, torch::Tensor& out);
// combine, then out[t] = sum + act(gate[t]) * rows[t] (the kernel core's gated add) in out's dtype: rows [tokens][hidden]
// and out FP32, BF16 or FP16, gate [tokens] (or [tokens][1]) or None with act -1; act 3 sigmoid, 4 the gate itself.
void combine_add(const torch::Tensor& y, const torch::Tensor& ids, const torch::Tensor& weights,
                 const std::optional<torch::Tensor>& slots, int64_t experts, bool skip_negative, const torch::Tensor& rows,
                 const std::optional<torch::Tensor>& gate, int64_t act, torch::Tensor& out);
// x [rows][cols] FP32 -> values int8 (2 * e2m1), scales FP32 [rows][cols / 16]: crit's declared NVFP4 quantizer.
void quantize_e2m1x2(const torch::Tensor& x, double global, torch::Tensor& values, torch::Tensor& scales);
// W4A4 gate/up operands of the planned routes for decode items: out [routes][hidden] BF16.
void a4_inputs(const torch::Tensor& x, int64_t top, const torch::Tensor& store, c10::ArrayRef<int64_t> layout,
               const torch::Tensor& item_slot, const torch::Tensor& item_routes, const torch::Tensor& item_count,
               torch::Tensor& out);
// The declared arithmetic (nvfp4 W4A4, int4 W4A8): the planned routes' inputs quantized per their experts, an
// expert's declared rows (gate_up [routes][2 * inter] or down [routes][hidden] FP32), the declared intermediate.
void declared_inputs(const torch::Tensor& x, int64_t top, const torch::Tensor& store, c10::ArrayRef<int64_t> layout,
                     const torch::Tensor& item_slot, const torch::Tensor& item_routes, const torch::Tensor& item_count,
                     torch::Tensor& values, torch::Tensor& scales);
void declared_rows(const torch::Tensor& values, const torch::Tensor& scales, const torch::Tensor& store,
                   c10::ArrayRef<int64_t> layout, bool gate_up, const torch::Tensor& item_slot,
                   const torch::Tensor& item_routes, const torch::Tensor& item_count, torch::Tensor& out);
void declared_intermediate(const torch::Tensor& gate_up, const torch::Tensor& store, c10::ArrayRef<int64_t> layout,
                           const torch::Tensor& item_slot, const torch::Tensor& item_routes,
                           const torch::Tensor& item_count, torch::Tensor& values, torch::Tensor& scales);
// The FP4 tensor-core arithmetic (grouped_experts.h): whether this build multiplies on this device's FP4 tensor
// cores; the planned routes' gate/up operands as E2M1 codes [routes][hidden / 2] and UE4M3 scales [routes][hidden /
// 16]; the gate/up rows into the intermediate's codes and scales; the down rows into y [routes][hidden] FP32.
bool fp4_available();
void fp4_inputs(const torch::Tensor& x, int64_t top, const torch::Tensor& store, c10::ArrayRef<int64_t> layout,
                const torch::Tensor& item_slot, const torch::Tensor& item_routes, const torch::Tensor& item_count,
                torch::Tensor& codes, torch::Tensor& scales);
void fp4_gate_up(const torch::Tensor& codes, const torch::Tensor& scales, const torch::Tensor& store,
                 c10::ArrayRef<int64_t> layout, const torch::Tensor& item_slot, const torch::Tensor& item_routes,
                 const torch::Tensor& item_count, torch::Tensor& h_codes, torch::Tensor& h_scales, int64_t tokens, int64_t tile);
void fp4_down(const torch::Tensor& h_codes, const torch::Tensor& h_scales, const torch::Tensor& store,
              c10::ArrayRef<int64_t> layout, const torch::Tensor& item_slot, const torch::Tensor& item_routes,
              const torch::Tensor& item_count, torch::Tensor& y, int64_t tokens, int64_t tile);
// plan_fp4_inputs, fp4_gate_up and fp4_down of decode items (width 8) in one persistent launch (1 to 32 routes); sync:
// the workspace's 35 int32s, zero.
void fp4_layer(const torch::Tensor& ids, const std::optional<torch::Tensor>& slots, int64_t experts, const torch::Tensor& x,
               int64_t top, const torch::Tensor& store, c10::ArrayRef<int64_t> layout, torch::Tensor& item_slot,
               torch::Tensor& item_routes, torch::Tensor& item_count, torch::Tensor& codes, torch::Tensor& scales,
               torch::Tensor& h_codes, torch::Tensor& h_scales, torch::Tensor& y, torch::Tensor& sync);
// fp4_layer with the routes computed in the launch from the router's logits (topk-routing's rule: grouped_experts.h's
// LayerRoute): ids and weights [tokens][top] are its outputs, no route launch before it.
void fp4_layer_routed(const torch::Tensor& logits, const std::optional<torch::Tensor>& bias, int64_t softmax,
                      int64_t before, int64_t renormalize, double epsilon, double floor, double scaling, int64_t round,
                      torch::Tensor& ids, torch::Tensor& weights, const std::optional<torch::Tensor>& slots,
                      const torch::Tensor& x, int64_t top, const torch::Tensor& store, c10::ArrayRef<int64_t> layout,
                      torch::Tensor& item_slot, torch::Tensor& item_routes, torch::Tensor& item_count,
                      torch::Tensor& codes, torch::Tensor& scales, torch::Tensor& h_codes, torch::Tensor& h_scales,
                      torch::Tensor& y, torch::Tensor& sync);
// The FP4 arithmetic at row scales (grouped_experts.h): rows quantized into `terms` FP4 terms at each route's own
// scale (codes [routes][terms * K / 2], scales [routes][terms * K / 16], rcp [routes]); the gate/up rows into h BF16;
// the down rows into y.
void fp4_rows(const torch::Tensor& rows, int64_t div, const torch::Tensor& item_slot, const torch::Tensor& item_routes,
              const torch::Tensor& item_count, int64_t terms, torch::Tensor& codes, torch::Tensor& scales,
              torch::Tensor& rcp);
void fp4_gate_up_rows(const torch::Tensor& codes, const torch::Tensor& scales, const torch::Tensor& rcp, int64_t terms,
                      const torch::Tensor& store, c10::ArrayRef<int64_t> layout, const torch::Tensor& item_slot,
                      const torch::Tensor& item_routes, const torch::Tensor& item_count, torch::Tensor& h,
                      int64_t tokens, int64_t tile);
void fp4_down_rows(const torch::Tensor& h_codes, const torch::Tensor& h_scales, const torch::Tensor& rcp, int64_t terms,
                   const torch::Tensor& store, c10::ArrayRef<int64_t> layout, const torch::Tensor& item_slot,
                   const torch::Tensor& item_routes, const torch::Tensor& item_count, torch::Tensor& y,
                   int64_t tokens, int64_t tile);
// The FP8 tensor-core arithmetic (grouped_experts.h): whether this build has the E4M3 MMA for this device; rows quantized
// per 128 values (codes [routes][K], FP32 scales [routes][K / 128]); the gate/up rows into h BF16; the down rows.
bool fp8_available();
// plan, then fp4_inputs (or fp8_inputs of rows read by route r / div), in one launch: ids [routes] <= 1024 routes.
void plan_fp4_inputs(const torch::Tensor& ids, const std::optional<torch::Tensor>& slots, int64_t experts,
                     const torch::Tensor& x, int64_t top, const torch::Tensor& store, c10::ArrayRef<int64_t> layout,
                     torch::Tensor& item_slot, torch::Tensor& item_routes, torch::Tensor& item_count,
                     torch::Tensor& codes, torch::Tensor& scales);
void plan_fp8_inputs(const torch::Tensor& ids, const std::optional<torch::Tensor>& slots, int64_t experts,
                     const torch::Tensor& rows, int64_t div, torch::Tensor& item_slot, torch::Tensor& item_routes,
                     torch::Tensor& item_count, torch::Tensor& codes, torch::Tensor& scales);
void fp8_inputs(const torch::Tensor& rows, int64_t div, const torch::Tensor& item_slot, const torch::Tensor& item_routes,
                const torch::Tensor& item_count, torch::Tensor& codes, torch::Tensor& scales);
void fp8_gate_up(const torch::Tensor& codes, const torch::Tensor& scales, const torch::Tensor& store,
                 c10::ArrayRef<int64_t> layout, const torch::Tensor& item_slot, const torch::Tensor& item_routes,
                 const torch::Tensor& item_count, torch::Tensor& h, int64_t tokens);
void fp8_down(const torch::Tensor& h_codes, const torch::Tensor& h_scales, const torch::Tensor& store,
              c10::ArrayRef<int64_t> layout, const torch::Tensor& item_slot, const torch::Tensor& item_routes,
              const torch::Tensor& item_count, torch::Tensor& y, int64_t tokens);
