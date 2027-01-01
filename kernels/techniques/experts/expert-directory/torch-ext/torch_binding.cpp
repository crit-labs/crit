#include <torch/library.h>

#include "registration.h"
#include "torch_binding.h"

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, ops) {
  ops.def("plan(Tensor! key_slot, Tensor! slot_key, Tensor! slot_ref, Tensor! slot_pin, Tensor! state, "
          "Tensor! counters, Tensor! seen, Tensor! route_counts, Tensor quota, int admit_quota, int layer, "
          "int experts, Tensor ids, int top, Tensor rows, Tensor! row_counters, Tensor ring, Tensor! out, "
          "Tensor! jobs, Tensor! job_count, Tensor! slot_last, Tensor victims, Tensor! recent, Tensor! pending, "
          "Tensor! range, bool link, Tensor place, Tensor kinds, int kind) -> ()");
  ops.def("fill(Tensor source, Tensor! store, Tensor jobs, Tensor job_count, int blocks, int vector, "
          "Tensor job_first, int bytes, Tensor spans, int experts) -> ()");
  ops.def("fill_program(Tensor source, Tensor! store, Tensor jobs, Tensor job_count, Tensor program, int shared, "
          "int blocks) -> ()");
  ops.def("post(int ready, int done, int status, int payload, int capacity, Tensor jobs, Tensor job_count, "
          "Tensor prior) -> ()");
  ops.def("exchange(int ready, int done, int status, int payload, int capacity, Tensor(a!) host, Tensor(b!) store, "
          "Tensor jobs, Tensor job_count, Tensor prior, Tensor(c!) state, int blocks) -> ()");
#if defined(CUDA_KERNEL)
  ops.impl("plan", torch::kCUDA, &plan);
  ops.impl("fill", torch::kCUDA, &fill);
  ops.impl("fill_program", torch::kCUDA, &fill_program);
  ops.impl("post", torch::kCUDA, &post);
  ops.impl("exchange", torch::kCUDA, &exchange);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
