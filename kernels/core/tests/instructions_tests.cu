// instructions.cuh on the device: asked for the first time inside a graph's capture, it names what a launched kernel
// says of the same code, and the capture holds nothing for it.
#include "check.cuh"
#include "crit_kcore/instructions.cuh"

using namespace crit::kcore;

int main() {
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    check::ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    check::ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    const int inside = instructions();
    check::ok(cudaStreamEndCapture(stream, &graph), "end capture");
    std::size_t nodes = 1;
    check::ok(cudaGraphGetNodes(graph, nullptr, &nodes), "nodes");
    check::report("asked inside a capture, nothing is launched", static_cast<long long>(nodes));

    const check::Flags f = check::flags();
    const int launched = (f.fp8_mma ? kFp8Mma : 0) | (f.block_scaled ? kBlockScaledMma : 0) |
                         (f.e2m1_cvt ? kE2m1Conversion : 0);
    check::report("the instructions of the device's code", inside != launched,
                  std::to_string(inside) + " for " + std::to_string(launched));
    check::ok(cudaGraphDestroy(graph), "graph");
    check::ok(cudaStreamDestroy(stream), "stream");
    return check::finish();
}
