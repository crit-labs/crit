// Every thread of an engine that is not a worker of the pool or the service: the host's helpers (crit_plugins.host's
// lanes). A helper runs on any CPU of the process while the host is quiet. When a batch or a handoff's job needs the
// cores (claim_cores: the pool's publisher and the service call it), the helpers that compute are moved at once to the
// helpers' own CPUs, the plan's, where none of the pool's workers runs, and go back when no batch and no job came for
// kHold. They are moved, not stopped: a helper that holds a lock or Python's interpreter goes on running, so nothing
// that waits for one waits for the pool to end.
//
// Helpers that wait in the kernel (Role::reads: a file's positioned reads) are listed and stay where they are.
//
// Native code built apart from Core (a plugin's library) starts its threads here through ThreadsRef: two addresses
// crit_plugins.host hands out (Host.native_threads), as PoolRef is the pool's.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>

namespace crit::host {

enum class Role : int { background = 0, reads = 1 };

// The cores are needed now: a batch is published or a job was posted. One relaxed look once the helpers are moved.
void claim_cores() noexcept;

}  // namespace crit::host

extern "C" {
// The helpers' CPUs while the cores are claimed (the plan's); n 0: they are not moved.
void crit_host_threads_plan(const int* cpus, int n);
// Lists the thread `tid` (the OS's id) of this process as a helper until leave; 0 where the OS moves no threads.
int crit_host_thread_enter(std::int64_t tid, int role);
void crit_host_thread_leave(std::int64_t tid);
// Starts run(context) on a helper of its own; null when no thread could start. join waits for its end and frees it.
void* crit_host_thread_start(void (*run)(void*), void* context, int role);
void crit_host_thread_join(void* thread);
void crit_host_claim_cores();
// helpers that compute, helpers that wait in the kernel, times the helpers were moved, 1 while they are.
void crit_host_threads_stats(std::uint64_t* out);
// The other logical CPUs of `cpu`'s physical core in the process's CPU set into out[capacity]; their count.
int crit_host_core_siblings(int cpu, int* out, int capacity);
}

namespace crit::host {

// The host's threads as native code built apart from it holds them.
struct ThreadsRef {
    using Start = void* (*)(void (*run)(void*), void* context, int role);
    using Join = void (*)(void* thread);
    Start start = nullptr;
    Join join = nullptr;
};

// One helper: runs `work` (which does not throw) until it returns; its destructor waits for that.
class Helper {
public:
    Helper() = default;
    Helper(ThreadsRef host, Role role, std::function<void()> work)
        : join_(host.join), work_(std::make_unique<std::function<void()>>(std::move(work))) {
        if(!host.start || !host.join) throw std::invalid_argument("a helper starts on the host's threads");
        thread_ = host.start([](void* context) { (*static_cast<std::function<void()>*>(context))(); }, work_.get(),
                             int(role));
        if(!thread_) throw std::runtime_error("the host could not start a thread");
    }
    Helper(Helper&& other) noexcept
        : join_(other.join_), work_(std::move(other.work_)), thread_(std::exchange(other.thread_, nullptr)) {}
    Helper& operator=(Helper&& other) noexcept {
        if(this != &other) {
            join();
            join_ = other.join_;
            work_ = std::move(other.work_);
            thread_ = std::exchange(other.thread_, nullptr);
        }
        return *this;
    }
    ~Helper() { join(); }
    void join() {
        if(thread_) join_(std::exchange(thread_, nullptr));
    }

private:
    ThreadsRef::Join join_ = nullptr;
    std::unique_ptr<std::function<void()>> work_;
    void* thread_ = nullptr;
};

}  // namespace crit::host
