#pragma once

#include <optional>

#include "crit_kcore/torch.cuh"

// logits [tokens][experts] FP32, BF16 or FP16 (rows of unit stride), bias [experts] FP32 or none -> ids [tokens][top]
// int64 and weights [tokens][top] FP32 (round 1 or 2: each the value of its rounding to BF16 or FP16), by the rule (softmax or sigmoid, scored before or after selection, renormalization with
// epsilon and floor, scaling).
void route(const torch::Tensor& logits, int64_t top, const std::optional<torch::Tensor>& bias, bool softmax,
           bool before, bool renormalize, double epsilon, double floor, double scaling, torch::Tensor& ids,
           torch::Tensor& weights, int64_t round);
