// Core's reading launches in a captured graph (graph_reads.cu): the weights its next products read, brought into the L2
// beside the launches that compute (crit_plugins.read_ahead). Shared by the pass (the CUDA compiler) and the torch module
// (graph_passes_module.cpp, the host compiler).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>

namespace crit_graph_reads {
constexpr int kSpans = 24;   // the spans of memory one launch reads
struct Spans {
  const unsigned char* at[kSpans];
  long long bytes[kSpans];
  int count;
};

// The last node the stream's capture recorded.
cudaError_t last_node(cudaStream_t stream, cudaGraphNode_t* node);

// Adds a launch of `blocks` blocks that reads the spans once the nodes of `after` are done, and that no node waits for.
cudaError_t add_read(cudaGraph_t graph, const cudaGraphNode_t* after, std::size_t count, const Spans& spans, int blocks,
                     cudaGraphNode_t* node);
}  // namespace crit_graph_reads
