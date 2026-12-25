// A captured graph's copies and fills as launches (crit_plugins.graphs.new_graph). A copy or a memset is a node of its
// own kind: the device leaves the kernels' queue for it and comes back, which costs a round as much as several launches
// whatever its size (4 bytes: 3 to 12 us on an RTX 5090, a one-block launch about 1). The pass runs once on the graph
// between its capture and its instantiation: it replaces each such node by a launch of move_kernel with the node's own
// edges, and copies that follow one another and touch nothing of each other's become one launch. The bytes written are
// the node's.
//
// A node stays as captured where a kernel cannot do its work: a pitched or an array copy, host memory the device does
// not map, a large copy to or from host memory (the copy engine's work).
#include "graph_copies.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "graph_calls.h"

namespace crit_graph_copies {
namespace {
constexpr int kThreads = 256;
constexpr int kRanges = 8;                       // copies one launch takes
constexpr std::size_t kHostBytes = 64 << 10;     // the largest copy to or from host memory a kernel makes
constexpr unsigned kBlocks = 2048;               // blocks a launch at most (each thread moves more past them)

struct Range {
  void* to;
  const void* from;   // null: a fill with `value`
  std::size_t bytes;
  std::uint32_t value;   // the four bytes a fill repeats from its first
};
struct Work {
  int count;
  Range range[kRanges];
};

template <class Unit>
__device__ __forceinline__ Unit repeated(std::uint32_t value) {
  Unit u;
  if constexpr (sizeof(Unit) == 1) u = Unit(value);
  else if constexpr (sizeof(Unit) == 4) u = value;
  else if constexpr (sizeof(Unit) == 8) u = make_uint2(value, value);
  else u = make_uint4(value, value, value, value);
  return u;
}

// The range in units its addresses are aligned to, thread i of `stride`, then the bytes past the last whole unit.
template <class Unit>
__device__ __forceinline__ void move(const Range& r, std::size_t i, std::size_t stride) {
  Unit* to = static_cast<Unit*>(r.to);
  const Unit* from = static_cast<const Unit*>(r.from);
  const std::size_t units = r.bytes / sizeof(Unit);
  if (from) for (std::size_t j = i; j < units; j += stride) to[j] = from[j];
  else for (std::size_t j = i; j < units; j += stride) to[j] = repeated<Unit>(r.value);
  if constexpr (sizeof(Unit) > 1)
    for (std::size_t j = units * sizeof(Unit) + i; j < r.bytes; j += stride)
      static_cast<unsigned char*>(r.to)[j] =
          r.from ? static_cast<const unsigned char*>(r.from)[j] : static_cast<unsigned char>(r.value >> 8 * (j & 3));
}

__global__ void __launch_bounds__(kThreads) move_kernel(const Work w) {
#if __CUDA_ARCH__ >= 900   // entered by a programmatic edge: wait for the launch before, then let the next one in
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
  const std::size_t i = std::size_t(blockIdx.x) * kThreads + threadIdx.x, stride = std::size_t(gridDim.x) * kThreads;
  for (int k = 0; k < w.count; ++k) {
    const Range& r = w.range[k];
    const std::uintptr_t at = reinterpret_cast<std::uintptr_t>(r.to) | reinterpret_cast<std::uintptr_t>(r.from);
    if (at % 16 == 0) move<uint4>(r, i, stride);
    else if (at % 8 == 0) move<uint2>(r, i, stride);
    else if (at % 4 == 0) move<std::uint32_t>(r, i, stride);
    else move<unsigned char>(r, i, stride);
  }
}

// `p` as a kernel addresses it (null where it cannot), `host` set for host memory.
void* device_address(const void* p, bool& host) {
  cudaPointerAttributes a{};
  if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  if (a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged) return const_cast<void*>(p);
  host = true;
  return a.type == cudaMemoryTypeHost ? a.devicePointer : nullptr;
}

const char* at(const cudaPitchedPtr& p, const cudaPos& pos) {
  return static_cast<const char*>(p.ptr) + pos.x + pos.y * p.pitch;
}

// The node's work as a range, or false where it stays a node.
bool range_of(cudaGraphNode_t node, cudaGraphNodeType type, Range& r) {
  bool host = false;
  if (type == cudaGraphNodeTypeMemset) {
    cudaMemsetParams p{};
    if (cudaGraphMemsetNodeGetParams(node, &p) != cudaSuccess || p.height > 1) return false;
    r.bytes = std::size_t(p.width) * p.elementSize;
    r.value = p.elementSize == 1 ? (p.value & 0xffu) * 0x01010101u : p.elementSize == 2 ? (p.value & 0xffffu) * 0x00010001u : p.value;
    r.from = nullptr;
    r.to = device_address(p.dst, host);
    return r.to && r.bytes && !host;
  }
  cudaMemcpy3DParms p{};
  if (cudaGraphMemcpyNodeGetParams(node, &p) != cudaSuccess || p.srcArray || p.dstArray || p.extent.height > 1 ||
      p.extent.depth > 1 || p.srcPos.z || p.dstPos.z || !p.extent.width)
    return false;
  r.bytes = p.extent.width;
  r.value = 0;
  r.from = device_address(at(p.srcPtr, p.srcPos), host);
  r.to = device_address(at(p.dstPtr, p.dstPos), host);
  return r.from && r.to && !(host && r.bytes > kHostBytes);
}

bool overlap(const void* a, std::size_t na, const void* b, std::size_t nb) {
  const char *x = static_cast<const char*>(a), *y = static_cast<const char*>(b);
  return x && y && x < y + nb && y < x + na;
}
// Whether the two ranges may run at once: neither writes what the other reads or writes.
bool apart(const Range& a, const Range& b) {
  return !overlap(a.to, a.bytes, b.to, b.bytes) && !overlap(a.to, a.bytes, b.from, b.bytes) &&
         !overlap(a.from, a.bytes, b.to, b.bytes);
}

struct Edges {
  std::vector<cudaGraphNode_t> nodes;
  std::vector<cudaGraphEdgeData> data;
};
cudaError_t dependencies(cudaGraphNode_t node, Edges& e) {
  std::size_t n = 0;
  if (const cudaError_t bad = CRIT_GRAPH(cudaGraphNodeGetDependencies)(node, nullptr, nullptr, &n)) return bad;
  e.nodes.resize(n);
  e.data.resize(n);
  return n ? CRIT_GRAPH(cudaGraphNodeGetDependencies)(node, e.nodes.data(), e.data.data(), &n) : cudaSuccess;
}
cudaError_t dependents(cudaGraphNode_t node, Edges& e) {
  std::size_t n = 0;
  if (const cudaError_t bad = CRIT_GRAPH(cudaGraphNodeGetDependentNodes)(node, nullptr, nullptr, &n)) return bad;
  e.nodes.resize(n);
  e.data.resize(n);
  return n ? CRIT_GRAPH(cudaGraphNodeGetDependentNodes)(node, e.nodes.data(), e.data.data(), &n) : cudaSuccess;
}

bool programmatic() {   // sm_90 on: a launch may start while the one before it runs, and wait for it
  int device = 0, major = 0;
  return cudaGetDevice(&device) == cudaSuccess &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 9;
}

// One launch in the place of `run`, nodes in a chain: the first one's dependencies, the last one's dependents.
cudaError_t replace(cudaGraph_t graph, const std::vector<cudaGraphNode_t>& run, const Work& work, bool early) {
  Edges before, after;
  if (const cudaError_t bad = dependencies(run.front(), before)) return bad;
  if (const cudaError_t bad = dependents(run.back(), after)) return bad;
  for (std::size_t i = 0; i < before.nodes.size(); ++i) {
    cudaGraphNodeType type;
    if (const cudaError_t bad = cudaGraphNodeGetType(before.nodes[i], &type)) return bad;
    before.data[i] = {};
    if (early && type == cudaGraphNodeTypeKernel) {
      before.data[i].from_port = cudaGraphKernelNodePortProgrammatic;
      before.data[i].type = cudaGraphDependencyTypeProgrammatic;
    }
  }
  std::size_t most = 0;
  for (int k = 0; k < work.count; ++k) most = std::max(most, work.range[k].bytes);
  void* args[] = {const_cast<Work*>(&work)};
  cudaGraphNodeParams p{};
  p.type = cudaGraphNodeTypeKernel;
  p.kernel.func = reinterpret_cast<void*>(&move_kernel);
  p.kernel.gridDim = dim3(std::min<std::size_t>(kBlocks, (most + kThreads * sizeof(uint4) - 1) / (kThreads * sizeof(uint4))));
  p.kernel.blockDim = dim3(kThreads);
  p.kernel.kernelParams = args;
  cudaGraphNode_t node;
  if (const cudaError_t bad = CRIT_GRAPH(cudaGraphAddNode)(&node, graph, before.nodes.data(), before.data.data(),
                                                           before.nodes.size(), &p))
    return bad;
  const std::vector<cudaGraphNode_t> from(after.nodes.size(), node);
  for (cudaGraphEdgeData& e : after.data) e = {};
  if (!from.empty())
    if (const cudaError_t bad = CRIT_GRAPH(cudaGraphAddDependencies)(graph, from.data(), after.nodes.data(),
                                                                     after.data.data(), from.size()))
      return bad;
  for (cudaGraphNode_t gone : run)
    if (const cudaError_t bad = cudaGraphDestroyNode(gone)) return bad;
  return cudaSuccess;
}
}  // namespace

cudaError_t launches(cudaGraph_t graph, Found& found) {
  std::size_t n = 0;
  if (const cudaError_t bad = cudaGraphGetNodes(graph, nullptr, &n)) return bad;
  std::vector<cudaGraphNode_t> nodes(n);
  if (n)
    if (const cudaError_t bad = cudaGraphGetNodes(graph, nodes.data(), &n)) return bad;
  const bool early = programmatic();
  std::vector<cudaGraphNode_t> run;   // copies that follow one another, read so far
  Work work{};
  const auto close = [&]() -> cudaError_t {
    if (run.empty()) return cudaSuccess;
    const cudaError_t bad = replace(graph, run, work, early);
    ++found.launches;
    run.clear();
    work = {};
    return bad;
  };
  for (cudaGraphNode_t node : nodes) {   // in the order they were captured
    cudaGraphNodeType type;
    if (const cudaError_t bad = cudaGraphNodeGetType(node, &type)) return bad;
    if (type != cudaGraphNodeTypeMemcpy && type != cudaGraphNodeTypeMemset) continue;
    Range r{};
    if (!range_of(node, type, r)) {
      ++found.kept;
      continue;
    }
    ++(type == cudaGraphNodeTypeMemset ? found.fills : found.copies);
    bool joins = !run.empty() && work.count < kRanges;
    if (joins) {
      Edges in, out;
      if (const cudaError_t bad = dependencies(node, in)) return bad;
      if (const cudaError_t bad = dependents(run.back(), out)) return bad;
      joins = in.nodes.size() == 1 && in.nodes[0] == run.back() && out.nodes.size() == 1;
      for (int k = 0; joins && k < work.count; ++k) joins = apart(work.range[k], r);
    }
    if (!joins)
      if (const cudaError_t bad = close()) return bad;
    run.push_back(node);
    work.range[work.count++] = r;
  }
  return close();
}
}  // namespace crit_graph_copies
