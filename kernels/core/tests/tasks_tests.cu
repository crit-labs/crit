// tasks.cuh on the device: a persistent launch's chain of dependent tasks (each stage's tasks read the stage before
// it, written by other blocks) gives every value at the device's resident blocks and at one block, twice in a row
// with no reset between (the last block out sets the launch's ints to zero).
#include "check.cuh"
#include "crit_kcore/device.cuh"
#include "crit_kcore/tasks.cuh"

using namespace crit::kcore;

constexpr int kStages = 8, kPer = 64, kThreads = 128, kInts = kTaskCounters + kStages;

// Task s * kPer + j, thread i: out[s][j][i] = 1 + out[s - 1][(j + 1) % kPer][i] (stage 0: j + i), so the value is
// s + (j + s) % kPer + i once every stage read the one before it whole.
__global__ void chain_kernel(int* sync, int* out) {
    __shared__ int slot;
    for(;;) {
        const int task = take_task(sync, slot);
        if(task >= kStages * kPer) break;
        const int s = task / kPer, j = task % kPer;
        int v = j + static_cast<int>(threadIdx.x);
        if(s > 0) {
            wait_count(sync + kTaskCounters + s - 1, kPer);
            v = 1 + __ldcg(out + ((s - 1) * kPer + (j + 1) % kPer) * kThreads + threadIdx.x);
        }
        out[(s * kPer + j) * kThreads + threadIdx.x] = v;
        count_done(sync + kTaskCounters + s);
    }
    end_tasks(sync, kInts);
}

int main() {
    check::flags();
    int* sync = check::dev<int>(kInts);
    int* out = check::dev<int>(kStages * kPer * kThreads);
    PerDevice<int> held;
    const int resident = resident_ctas(held, chain_kernel, kThreads, 0);
    for(const int blocks : {resident, 1}) {
        for(int call = 0; call < 2; ++call) {
            check::ok(cudaMemset(out, 0xff, sizeof(int) * kStages * kPer * kThreads), "cudaMemset");
            chain_kernel<<<blocks, kThreads>>>(sync, out);
            check::ok(cudaGetLastError(), "launch");
            const auto got = check::get(out, kStages * kPer * kThreads);
            long long bad = 0;
            for(int s = 0; s < kStages; ++s)
                for(int j = 0; j < kPer; ++j)
                    for(int i = 0; i < kThreads; ++i) bad += got[(s * kPer + j) * kThreads + i] != s + (j + s) % kPer + i;
            const auto ints = check::get(sync, kInts);
            for(const int v : ints) bad += v != 0;
            check::report(blocks == 1 ? "tasks: one block, every value, the ints back to zero"
                                      : "tasks: the resident blocks, every value, the ints back to zero",
                          bad);
        }
    }
    cudaFree(sync);
    cudaFree(out);
    return check::finish();
}
