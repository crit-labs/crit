#pragma once

#include "crit_kcore/torch.cuh"

// The directory's launches (directory_cuda/directory_ops.cu): an empty tensor stands for an absent buffer.
//
// plan: one routed layer's plan (or a prompt chunk's layer into ring slots) on the device directory: the slot table
// `out` [experts] and the copies `jobs` [experts + 1][2] with their count `job_count` [1]. place [slots + 1]: what the
// table and the copies name a slot by (empty: its number); kinds [slots + 1] and kind: the slots the clock may give
// this layer's misses (empty: every slot).
void plan(const torch::Tensor& key_slot, const torch::Tensor& slot_key, const torch::Tensor& slot_ref,
          const torch::Tensor& slot_pin, const torch::Tensor& state, const torch::Tensor& counters,
          const torch::Tensor& seen, const torch::Tensor& route_counts, const torch::Tensor& quota, int64_t admit_quota,
          int64_t layer, int64_t experts, const torch::Tensor& ids, int64_t top, const torch::Tensor& rows,
          const torch::Tensor& row_counters, const torch::Tensor& ring, const torch::Tensor& out,
          const torch::Tensor& jobs, const torch::Tensor& job_count, const torch::Tensor& slot_last,
          const torch::Tensor& victims, const torch::Tensor& recent, const torch::Tensor& pending,
          const torch::Tensor& range, bool link, const torch::Tensor& place, const torch::Tensor& kinds, int64_t kind);
// fill: a plan's copies (key -> slot) from the device-readable store `source` [keys][bundle] into `store`
// [slots][bundle], `vector` bytes a load, over `blocks` blocks (0: half the multiprocessors); job_first [1] or empty;
// bytes: the first bytes of each bundle to copy (0: all), for bundles smaller than their slot; spans [layers][2] int64
// (or empty): source is flat, layer l's `experts` bundles of spans[l][1] bytes each lie from byte spans[l][0] on.
void fill(const torch::Tensor& source, const torch::Tensor& store, const torch::Tensor& jobs,
          const torch::Tensor& job_count, int64_t blocks, int64_t vector, const torch::Tensor& job_first,
          int64_t bytes, const torch::Tensor& spans, int64_t experts);
// fill_program: the same from a store in another layout, rebuilt by a program [ops][8] int64 (expert_store.csf_layout).
void fill_program(const torch::Tensor& source, const torch::Tensor& store, const torch::Tensor& jobs,
                  const torch::Tensor& job_count, const torch::Tensor& program, int64_t shared, int64_t blocks);
// post: a plan's copies as a file tier's job in a handoff slot (its device addresses ready, done, status, payload):
// each copy's key and the key its slot held before the plan (prior [slots + 1], the slots' keys then); a plan of no
// copies answers the slot itself.
void post(int64_t ready, int64_t done, int64_t status, int64_t payload, int64_t capacity, const torch::Tensor& jobs,
          const torch::Tensor& job_count, const torch::Tensor& prior);
// exchange: after the handoff's join, each copy's slot of `store` [slots][bundle] swapped with the row of `host`
// [rows][pitch] (mapped host memory the device writes) the host answered with; state[2] gets bit 4 where it failed.
void exchange(int64_t ready, int64_t done, int64_t status, int64_t payload, int64_t capacity,
              const torch::Tensor& host, const torch::Tensor& store, const torch::Tensor& jobs,
              const torch::Tensor& job_count, const torch::Tensor& prior, const torch::Tensor& state, int64_t blocks);
