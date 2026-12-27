// The host's helpers; see threads.h.
#include "threads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <fstream>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace crit::host {
namespace {

constexpr std::int64_t kHoldUs = 50000;   // the helpers stay moved this long after the last batch or job

std::int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

class Helpers {
public:
    static Helpers& instance() {
        static auto* all = new Helpers;   // for the process's life: its keeper may outlive every static
        return *all;
    }

    void claim() noexcept {
        last_us_.store(now_us(), std::memory_order_seq_cst);
        if(claimed_.load(std::memory_order_seq_cst) || !computing_.load(std::memory_order_seq_cst)) return;
        try {
            const std::lock_guard lock(mutex_);
            take();
        } catch(...) {   // a mutex that cannot be locked: the helpers stay where they are
        }
    }

    void plan(const int* cpus, int n) {
        const std::lock_guard lock(mutex_);
        const bool moved = claimed_.load();
        if(moved) give_back();
        own_.assign(cpus, cpus + std::max(0, n));
        if(moved) take();
    }

    bool enter(std::int64_t tid, Role role) {
#if defined(__linux__)
        const std::lock_guard lock(mutex_);
        if(role == Role::reads) {
            waiting_.fetch_add(1);
            entries_.push_back({tid, role});
            home(tid);
            return true;
        }
        entries_.push_back({tid, role});
        computing_.fetch_add(1, std::memory_order_seq_cst);   // before last_us_ is read: claim() writes it, then reads this
        if(claimed_.load()) place(tid, own_);
        else {
            home(tid);
            if(now_us() - last_us_.load(std::memory_order_seq_cst) < kHoldUs) take();
        }
        return true;
#else
        (void)tid;
        (void)role;
        return false;
#endif
    }

    void leave(std::int64_t tid) {
        const std::lock_guard lock(mutex_);
        const auto found = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.tid == tid; });
        if(found == entries_.end()) return;
        (found->role == Role::reads ? waiting_ : computing_).fetch_sub(1);
        entries_.erase(found);
    }

    void stats(std::uint64_t* out) const {
        out[0] = std::uint64_t(computing_.load());
        out[1] = std::uint64_t(waiting_.load());
        out[2] = moves_.load();
        out[3] = claimed_.load() ? 1 : 0;
    }

private:
    struct Entry {
        std::int64_t tid;
        Role role;
    };

    // Under mutex_: the helpers that compute to their own CPUs, and the keeper that brings them back.
    void take() {
        if(claimed_.exchange(true) || own_.empty()) return;
        for(const auto& e : entries_)
            if(e.role == Role::background) place(e.tid, own_);
        moves_.fetch_add(1);
        if(!keeper_) {
            std::thread([this] { keep(); }).detach();
            keeper_ = true;
        }
        wake_.notify_one();
    }

    void give_back() {
        for(const auto& e : entries_)
            if(e.role == Role::background) home(e.tid);
        claimed_.store(false, std::memory_order_seq_cst);
    }

    void keep() {
        std::unique_lock lock(mutex_);
        for(;;) {
            wake_.wait(lock, [&] { return claimed_.load(); });
            const std::int64_t left = last_us_.load(std::memory_order_seq_cst) + kHoldUs - now_us();
            if(left > 0) {
                lock.unlock();
                std::this_thread::sleep_for(std::chrono::microseconds(left));
                lock.lock();
                continue;
            }
            give_back();
            if(now_us() - last_us_.load(std::memory_order_seq_cst) < kHoldUs) take();   // a batch came meanwhile
        }
    }

    static void place(std::int64_t tid, const std::vector<int>& cpus) noexcept {
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        for(const int cpu : cpus)
            if(cpu >= 0 && cpu < CPU_SETSIZE) CPU_SET(cpu, &set);
        if(CPU_COUNT(&set)) sched_setaffinity(pid_t(tid), sizeof(set), &set);   // a thread that ended: nothing to move
#else
        (void)tid;
        (void)cpus;
#endif
    }

    // Where the process may run (its first thread's set): a helper started by a pinned thread inherits that pin.
    static void home(std::int64_t tid) noexcept {
#if defined(__linux__)
        cpu_set_t set;
        CPU_ZERO(&set);
        if(sched_getaffinity(getpid(), sizeof(set), &set) == 0) sched_setaffinity(pid_t(tid), sizeof(set), &set);
#else
        (void)tid;
#endif
    }

    std::mutex mutex_;   // entries_, own_ and the moves
    std::condition_variable wake_;
    std::vector<Entry> entries_;
    std::vector<int> own_;
    bool keeper_ = false;
    std::atomic<bool> claimed_{false};
    std::atomic<int> computing_{0}, waiting_{0};
    std::atomic<std::int64_t> last_us_{-kHoldUs};
    std::atomic<std::uint64_t> moves_{0};
};

struct Started {
    std::thread thread;
};

std::int64_t own_tid() noexcept {
#if defined(__linux__)
    return std::int64_t(syscall(SYS_gettid));
#else
    return 0;
#endif
}

}  // namespace

void claim_cores() noexcept { Helpers::instance().claim(); }

}  // namespace crit::host

extern "C" {

void crit_host_threads_plan(const int* cpus, int n) { crit::host::Helpers::instance().plan(cpus, n); }

int crit_host_thread_enter(std::int64_t tid, int role) {
    return crit::host::Helpers::instance().enter(tid, crit::host::Role(role)) ? 1 : 0;
}

void crit_host_thread_leave(std::int64_t tid) { crit::host::Helpers::instance().leave(tid); }

void* crit_host_thread_start(void (*run)(void*), void* context, int role) {
    try {
        auto started = std::make_unique<crit::host::Started>();
        started->thread = std::thread([run, context, role] {
            const auto tid = crit::host::own_tid();
            auto& all = crit::host::Helpers::instance();
            all.enter(tid, crit::host::Role(role));
            run(context);
            all.leave(tid);
        });
        return started.release();
    } catch(...) {
        return nullptr;
    }
}

void crit_host_thread_join(void* thread) {
    const std::unique_ptr<crit::host::Started> started(static_cast<crit::host::Started*>(thread));
    if(started) started->thread.join();
}

void crit_host_claim_cores() { crit::host::claim_cores(); }

void crit_host_threads_stats(std::uint64_t* out) { crit::host::Helpers::instance().stats(out); }

int crit_host_core_siblings(int cpu, int* out, int capacity) {
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if(sched_getaffinity(getpid(), sizeof(allowed), &allowed) != 0) return 0;
    const auto of = [](int c, int& core, int& package) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream a(base + "core_id"), b(base + "physical_package_id");
        return bool(a >> core) && bool(b >> package);
    };
    int core = 0, package = 0, found = 0;
    if(!of(cpu, core, package)) return 0;
    const int n = int(std::thread::hardware_concurrency());
    for(int c = 0; c < n; ++c) {
        int other = 0, where = 0;
        if(c == cpu || !CPU_ISSET(c, &allowed) || !of(c, other, where) || other != core || where != package) continue;
        if(found < capacity) out[found] = c;
        ++found;
    }
    return std::min(found, capacity);
#else
    (void)cpu;
    (void)out;
    (void)capacity;
    return 0;
#endif
}

}  // extern "C"
