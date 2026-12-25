// Core's pass over a captured graph (graph_copies.cu): its memory copies and fills turned into kernel launches. Shared
// by the pass (the CUDA compiler) and the torch module (graph_passes_module.cpp, the host compiler).
#pragma once
#include <cuda_runtime.h>

namespace crit_graph_copies {
struct Found {
  int copies = 0;     // copy nodes turned into launches
  int fills = 0;      // memset nodes turned into launches
  int launches = 0;   // the launches that took their place
  int kept = 0;       // memory nodes left as they were captured
};

cudaError_t launches(cudaGraph_t graph, Found& found);
}  // namespace crit_graph_copies
