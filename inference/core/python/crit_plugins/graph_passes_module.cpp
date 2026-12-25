// Core's passes over a captured graph as a torch module (graph_copies.cu, graph_reads.cu): host code alone, built by the
// host compiler.
#include <torch/extension.h>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <c10/cuda/CUDAException.h>

#include "graph_copies.h"
#include "graph_reads.h"

namespace {
std::map<std::string, int> launches(std::uintptr_t graph) {
  crit_graph_copies::Found found;
  C10_CUDA_CHECK(crit_graph_copies::launches(reinterpret_cast<cudaGraph_t>(graph), found));
  return {{"copies", found.copies}, {"fills", found.fills}, {"launches", found.launches}, {"kept", found.kept}};
}

std::uintptr_t last_node(std::uintptr_t stream) {
  cudaGraphNode_t node = nullptr;
  C10_CUDA_CHECK(crit_graph_reads::last_node(reinterpret_cast<cudaStream_t>(stream), &node));
  return reinterpret_cast<std::uintptr_t>(node);
}

std::uintptr_t add_read(std::uintptr_t graph, const std::vector<std::uintptr_t>& after,
                        const std::vector<std::pair<std::uintptr_t, long long>>& spans, int blocks) {
  TORCH_CHECK(!spans.empty() && spans.size() <= crit_graph_reads::kSpans, "a launch reads 1 to ", crit_graph_reads::kSpans,
              " spans, not ", spans.size());
  TORCH_CHECK(blocks > 0, "a launch has at least one block");
  crit_graph_reads::Spans s{};
  for (const auto& [at, bytes] : spans) {
    s.at[s.count] = reinterpret_cast<const unsigned char*>(at);
    s.bytes[s.count++] = bytes;
  }
  std::vector<cudaGraphNode_t> nodes;
  for (const std::uintptr_t node : after) nodes.push_back(reinterpret_cast<cudaGraphNode_t>(node));
  cudaGraphNode_t made = nullptr;
  C10_CUDA_CHECK(crit_graph_reads::add_read(reinterpret_cast<cudaGraph_t>(graph), nodes.data(), nodes.size(), s, blocks,
                                            &made));
  return reinterpret_cast<std::uintptr_t>(made);
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("launches", &launches, "a captured graph's copies and fills turned into launches, before it is instantiated");
  m.def("last_node", &last_node, "the last node a capturing stream recorded");
  m.def("add_read", &add_read, "adds a launch that reads spans of device memory after the nodes given; its node");
  m.attr("SPANS") = crit_graph_reads::kSpans;
}
