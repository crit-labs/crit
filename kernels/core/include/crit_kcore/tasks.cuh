// crit's kernel core: the tasks of a persistent launch (kernels/core/README.md, "tasks"). A persistent kernel's grid is
// the blocks the device holds at once (device.cuh's resident_ctas); each block takes tasks from one queue in a fixed
// order until the queue is empty, and a task that reads what earlier tasks write waits on their counter. A task waits
// only on tasks before it in the queue, which blocks that are running hold, so the launch cannot deadlock, whatever
// the device holds. The launch's ints (the queue, the blocks out, the caller's counters) start at zero, and the last
// block out sets them to zero again, so the next launch, or a captured graph's replay, needs no reset.
//
//   int* sync: [kTaskQueue] the next task, [kTasksOut] the blocks done, then the caller's counters (kTaskCounters on).
//   for(;;) { const int task = take_task(sync, slot); if(task >= total) break; ... wait_count(c, n) ... count_done(c); }
//   end_tasks(sync, ints);
//
// Writes a task makes before count_done are visible to a task that passed wait_count on the same counter; read them
// through L2 (__ldcg), never through the read-only path (__ldg), which may hold an older copy.
#pragma once

namespace crit::kcore {

constexpr int kTaskQueue = 0, kTasksOut = 1, kTaskCounters = 2;

// An int other blocks write, with acquire order at the GPU's scope.
__device__ __forceinline__ int load_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// The block's next task (thread 0 takes it from the queue; `slot` a shared int every thread reads it from). Every
// thread of the block calls it.
__device__ __forceinline__ int take_task(int* sync, int& slot) {
    if(threadIdx.x == 0) slot = atomicAdd(sync + kTaskQueue, 1);
    __syncthreads();
    const int task = slot;
    __syncthreads();
    return task;
}

// Waits until *counter >= target (thread 0 polls; the block proceeds together). Every thread of the block calls it.
__device__ __forceinline__ void wait_count(const int* counter, int target) {
    if(threadIdx.x == 0)
        while(load_acquire(counter) < target) __nanosleep(32);
    __syncthreads();
}

// Counts the block's task into *counter once every thread's writes are done. Every thread of the block calls it.
__device__ __forceinline__ void count_done(int* counter) {
    __syncthreads();
    if(threadIdx.x == 0) {
        __threadfence();
        atomicAdd(counter, 1);
    }
}

// The block is out of tasks: the last block out sets the launch's `ints` ints to zero. Every thread calls it.
__device__ __forceinline__ void end_tasks(int* sync, int ints) {
    __syncthreads();
    if(threadIdx.x == 0) {
        __threadfence();
        if(atomicAdd(sync + kTasksOut, 1) == static_cast<int>(gridDim.x) - 1) {
            for(int i = 0; i < ints; ++i) atomicExch(sync + i, 0);
            __threadfence();
        }
    }
}

}  // namespace crit::kcore
