// Launches that read weights into the GPU's L2 cache ahead of the products that multiply by them (crit_plugins.read_ahead):
// nodes added to a captured graph before it is instantiated. A launch writes nothing and nothing waits for it, so the
// graph computes what it did.
#include "graph_reads.h"

#include <vector>

#include "graph_calls.h"

namespace crit_graph_reads {
namespace {
constexpr int kThreads = 512;
constexpr int kSector = 32;   // the bytes the L2 fetches at once: a read of one word brings in all of them
constexpr int kAtOnce = 4;    // reads a thread has under way

__global__ void __launch_bounds__(kThreads) read_kernel(const Spans s) {
  for (int k = 0; k < s.count; ++k) {
    const long long sectors = s.bytes[k] / kSector, per = (sectors + gridDim.x - 1) / gridDim.x;
    const long long first = per * blockIdx.x, end = min(first + per, sectors);
    const unsigned char* at = s.at[k];
    for (long long i = first + threadIdx.x; i < end; i += (long long)kThreads * kAtOnce) {
      unsigned word[kAtOnce];
#pragma unroll
      for (int u = 0; u < kAtOnce; ++u) {
        const long long j = i + (long long)kThreads * u;
        word[u] = j < end ? *reinterpret_cast<const volatile unsigned*>(at + j * kSector) : 0u;
      }
      asm volatile("" ::"r"(word[0] ^ word[1] ^ word[2] ^ word[3]));   // the reads are the launch's whole work
    }
  }
}
}  // namespace

cudaError_t last_node(cudaStream_t stream, cudaGraphNode_t* node) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const cudaGraphNode_t* last = nullptr;
  const cudaGraphEdgeData* edges = nullptr;
  std::size_t n = 0;
  if (const cudaError_t bad = CRIT_CAPTURE_INFO(stream, &status, nullptr, nullptr, &last, &edges, &n)) return bad;
  if (status != cudaStreamCaptureStatusActive || n != 1) return cudaErrorIllegalState;
  *node = last[0];
  return cudaSuccess;
}

cudaError_t add_read(cudaGraph_t graph, const cudaGraphNode_t* after, std::size_t count, const Spans& spans, int blocks,
                     cudaGraphNode_t* node) {
  const std::vector<cudaGraphEdgeData> edges(count);
  void* args[] = {const_cast<Spans*>(&spans)};
  cudaGraphNodeParams p{};
  p.type = cudaGraphNodeTypeKernel;
  p.kernel.func = reinterpret_cast<void*>(&read_kernel);
  p.kernel.gridDim = dim3(blocks);
  p.kernel.blockDim = dim3(kThreads);
  p.kernel.kernelParams = args;
  return CRIT_GRAPH(cudaGraphAddNode)(node, graph, after, edges.data(), count, &p);
}
}  // namespace crit_graph_reads
