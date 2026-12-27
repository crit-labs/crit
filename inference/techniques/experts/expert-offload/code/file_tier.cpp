// The file tier on the host: every expert's bundle in one file, some of them in rows of host memory the device reads
// and writes (file_store.py makes both), and the job that serves a layer's misses inside the device's stream.
//
// A bundle is held once: in a slot of the device's cache, or in a row here, or in the file alone. A miss is an
// exchange. The device posts the experts its plan copies in and, for each, the expert whose bytes the slot holds now;
// serve() answers with a row that holds the wanted bundle (kept there, or just read from the file into a free row, or
// into the row kept longest), and the device then swaps slot and row. The row is the evicted expert's from there on,
// so nothing is copied twice and the host's copy is always whole.
//
// The device swaps after serve() has answered, and posts the next job behind the swap in its stream. So a row an
// answer names is touched again only from the next job on: a row left without an expert waits in `leaving_` until then.
//
// Reads are positioned reads of whole blocks, past the page cache where the file system allows, a bundle in pieces of
// `piece` bytes over `depth` threads (the host's readers, crit_plugins.host threads.h) and the caller: a drive gives
// one bundle sooner in a few pieces at once.
//
// The payload of a job (expert-directory's post): header {count, capacity, 0, 0} uint32, then keys, evicted and rows,
// int32 [capacity] each.
#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "threads.h"

namespace {

constexpr int kNone = -1;

// A piece of a bundle for the readers: `bytes` of the file at `offset` into `row` (null: a buffer of the reader's own),
// or, with offset -1, what the row holds already; then its first `out_bytes` to `out`, where there is one.
struct Piece {
    std::int64_t offset;
    std::size_t bytes;
    std::uint8_t* row;
    std::uint8_t* out = nullptr;
    std::size_t out_bytes = 0;
};

[[noreturn]] void fail(const std::string& what) {
    throw std::runtime_error(what + ": " + std::strerror(errno));
}

class FileTier {
public:
    FileTier(const char* path, std::int64_t keys, std::int64_t pitch, std::uint8_t* rows, int count, int depth,
             std::int64_t piece, crit::host::ThreadsRef host)
        : pitch_(pitch), piece_(piece), rows_(rows), where_(std::size_t(keys), kNone), key_of_(std::size_t(count), kNone),
          kept_(std::size_t(count)) {
#ifdef O_DIRECT
        fd_ = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if(fd_ >= 0) {   // a file system may take the flag and refuse the reads
            alignas(kBlock) std::uint8_t block[kBlock];
            direct_ = ::pread(fd_, block, kBlock, 0) == ssize_t(kBlock);
            if(!direct_) {
                ::close(fd_);
                fd_ = -1;
            }
        }
#endif
        if(fd_ < 0) fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        if(fd_ < 0) fail(std::string("the experts' file ") + path);
        for(int r = count - 1; r >= 0; --r) free_.push_back(r);
        try {
            for(int i = 1; i < depth; ++i) readers_.emplace_back(host, crit::host::Role::reads, [this] { work(); });
        } catch(...) {
            stop();
            throw;
        }
    }

    ~FileTier() { stop(); }

    // One layer's exchange, before the device's half of it.
    void exchange(const std::int32_t* keys, const std::int32_t* evicted, std::int32_t* rows, int count) {
        const std::lock_guard<std::mutex> lock(mutex_);
        free_.insert(free_.end(), leaving_.begin(), leaving_.end());
        leaving_.clear();
        for(int i = 0; i < count; ++i) {   // the ones kept here first: no other may take their rows
            const int row = where_.at(std::size_t(keys[i]));
            rows[i] = row;
            if(row == kNone) continue;
            drop(row);
            ++host_hits;
        }
        std::vector<Piece> pieces;
        for(int i = 0; i < count; ++i)
            if(rows[i] == kNone) {
                add(std::int64_t(keys[i]) * pitch_, bytes(rows[i] = take()), pieces);
                ++file_reads;
            }
        read(pieces);
        for(int i = 0; i < count; ++i) {
            if(evicted[i] >= 0 && where_.at(std::size_t(evicted[i])) == kNone) keep(evicted[i], rows[i]);
            else leaving_.push_back(rows[i]);
        }
    }

    // Bundles for the host's own use, each of `size` bytes, into into + i * stride. No exchange is under way (the
    // caller waited for the device). keeps: the rows keep their copies, and a bundle read from the file fills a row no
    // expert has: a prompt goes through every expert again and again, so none leaves a row for another here.
    void copy(const std::int64_t* keys, int count, std::uint8_t* into, std::int64_t stride, std::int64_t size, bool keeps) {
        const std::lock_guard<std::mutex> lock(mutex_);
        free_.insert(free_.end(), leaving_.begin(), leaving_.end());
        leaving_.clear();
        std::vector<Piece> pieces;
        std::vector<int> held(std::size_t(count), kNone), made(std::size_t(count), kNone);
        for(int i = 0; i < count; ++i) {
            const int row = held[std::size_t(i)] = where_.at(std::size_t(keys[i]));
            if(row == kNone && keeps && !free_.empty()) {
                made[std::size_t(i)] = free_.back();
                free_.pop_back();
            }
            const int at = row == kNone ? made[std::size_t(i)] : row;
            const std::size_t first = pieces.size();
            add(row == kNone ? keys[i] * pitch_ : -1, at == kNone ? nullptr : bytes(at), pieces);
            for(std::size_t p = first; p < pieces.size(); ++p) {
                const std::int64_t from = std::int64_t(p - first) * piece_;
                pieces[p].out = into + i * stride + from;
                pieces[p].out_bytes = std::size_t(std::clamp<std::int64_t>(size - from, 0, std::int64_t(pieces[p].bytes)));
            }
            ++(row == kNone ? file_reads : host_hits);
        }
        try {
            read(pieces);
        } catch(...) {
            for(const int row : made)
                if(row != kNone) free_.push_back(row);
            throw;
        }
        for(int i = 0; i < count; ++i) {
            const int row = made[std::size_t(i)];
            if(row != kNone) {
                if(where_[std::size_t(keys[i])] == kNone) keep(int(keys[i]), row);
                else free_.push_back(row);   // the same expert twice in one call
            } else if(!keeps && held[std::size_t(i)] != kNone && where_[std::size_t(keys[i])] == held[std::size_t(i)]) {
                drop(held[std::size_t(i)]);
                free_.push_back(held[std::size_t(i)]);
            }
        }
    }

    // out: experts kept in the rows, host hits, experts read, retained, dropped, bytes read, direct
    void stats(std::int64_t* out) {
        const std::lock_guard<std::mutex> lock(mutex_);
        const std::int64_t found[] = {std::int64_t(order_.size()), host_hits, file_reads, retained, dropped,
                                      file_reads * pitch_, direct_ ? 1 : 0};
        std::memcpy(out, found, sizeof found);
    }

    // The expert each row keeps, or -1.
    void held(std::int32_t* out) {
        const std::lock_guard<std::mutex> lock(mutex_);
        for(std::size_t r = 0; r < key_of_.size(); ++r) out[r] = key_of_[r];
    }

private:
    static constexpr std::size_t kBlock = 4096;

    std::uint8_t* bytes(int row) const { return rows_ + row * pitch_; }

    void keep(int key, int row) {
        where_[std::size_t(key)] = row;
        key_of_[std::size_t(row)] = key;
        kept_[std::size_t(row)] = order_.insert(order_.end(), row);
        ++retained;
    }

    void drop(int row) {
        where_[std::size_t(key_of_[std::size_t(row)])] = kNone;
        key_of_[std::size_t(row)] = kNone;
        order_.erase(kept_[std::size_t(row)]);
    }

    int take() {
        if(!free_.empty()) {
            const int row = free_.back();
            free_.pop_back();
            return row;
        }
        if(order_.empty()) throw std::runtime_error("the file tier has fewer rows of host memory than one job copies");
        const int row = order_.front();
        drop(row);
        ++dropped;
        return row;
    }

    void add(std::int64_t offset, std::uint8_t* row, std::vector<Piece>& pieces) const {
        for(std::int64_t at = 0; at < pitch_; at += piece_)
            pieces.push_back({offset < 0 ? -1 : offset + at, std::size_t(std::min(piece_, pitch_ - at)),
                              row ? row + at : nullptr});
    }

    void one(const Piece& piece) const {
        std::uint8_t* row = piece.row;
        if(!row) {
            thread_local std::vector<std::uint8_t> own;
            if(own.size() < piece.bytes + kBlock) own.resize(piece.bytes + kBlock);
            row = own.data() + (kBlock - reinterpret_cast<std::uintptr_t>(own.data()) % kBlock) % kBlock;
        }
        for(std::size_t got = piece.offset < 0 ? piece.bytes : 0; got < piece.bytes;) {
            const ssize_t n = ::pread(fd_, row + got, piece.bytes - got, piece.offset + std::int64_t(got));
            if(n < 0 && errno == EINTR) continue;
            if(n < 0) fail("a read of the experts' file");
            if(!n) throw std::runtime_error("the experts' file ends before its last bundle");
            got += std::size_t(n);
        }
        if(piece.out_bytes) std::memcpy(piece.out, row, piece.out_bytes);
    }

    // Every piece served, on the readers and this thread; the first failure is thrown once all have ended.
    void read(const std::vector<Piece>& pieces) {
        if(pieces.empty()) return;
        std::unique_lock<std::mutex> lock(queue_mutex_);
        failure_.clear();
        queue_.assign(pieces.begin(), pieces.end());
        left_ = pieces.size();
        lock.unlock();
        if(pieces.size() > 1) wake_.notify_all();
        lock.lock();
        while(!queue_.empty()) next(lock);
        done_.wait(lock, [this] { return !left_; });
        if(!failure_.empty()) throw std::runtime_error(failure_);
    }

    void next(std::unique_lock<std::mutex>& lock) {
        const Piece piece = queue_.front();
        queue_.pop_front();
        lock.unlock();
        std::string why;
        try {
            one(piece);
        } catch(const std::exception& error) {
            why = error.what();
        }
        lock.lock();
        if(failure_.empty()) failure_ = why;
        if(!--left_) done_.notify_all();
    }

    void work() {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        while(true) {
            wake_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
            if(stopping_) return;
            next(lock);
        }
    }

    void stop() {
        {
            const std::lock_guard<std::mutex> lock(queue_mutex_);
            stopping_ = true;
        }
        wake_.notify_all();
        readers_.clear();
        if(fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }

    const std::int64_t pitch_, piece_;
    std::uint8_t* const rows_;
    std::mutex mutex_;                          // the rows and what they keep: one job or copy at a time
    std::vector<int> where_, key_of_;           // expert -> row, row -> expert
    std::vector<std::list<int>::iterator> kept_;
    std::list<int> order_;                      // the rows that keep an expert, the one kept longest first
    std::vector<int> free_, leaving_;           // rows without an expert; those the device may still be writing
    int fd_ = -1;
    bool direct_ = false;
    std::mutex queue_mutex_;
    std::condition_variable wake_, done_;
    std::deque<Piece> queue_;
    std::size_t left_ = 0;
    std::string failure_;
    bool stopping_ = false;
    std::vector<crit::host::Helper> readers_;

public:
    std::int64_t host_hits = 0, file_reads = 0, retained = 0, dropped = 0;
};

template <class Work>
int guarded(char* error, std::uint64_t size, Work work) {
    try {
        work();
        return 0;
    } catch(const std::exception& failure) {
        if(error && size) std::snprintf(error, size, "%s", failure.what());
        return 1;
    }
}

}  // namespace

extern "C" {

void* crit_file_tier_open(const char* path, std::int64_t keys, std::int64_t pitch, void* rows, int count, int depth,
                          std::int64_t piece, void* start, void* join, char* error, std::uint64_t size) {
    void* made = nullptr;
    guarded(error, size, [&] {
        made = new FileTier(path, keys, pitch, static_cast<std::uint8_t*>(rows), count, depth, piece,
                            {reinterpret_cast<crit::host::ThreadsRef::Start>(start),
                             reinterpret_cast<crit::host::ThreadsRef::Join>(join)});
    });
    return made;
}

void crit_file_tier_close(void* tier) { delete static_cast<FileTier*>(tier); }

// A handoff's handler (crit_plugins.host): the job of one slot.
int crit_file_tier_serve(void* tier, std::uint64_t, void* payload, std::uint64_t bytes, char* error, std::uint64_t size) {
    return guarded(error, size, [&] {
        auto* header = static_cast<std::uint32_t*>(payload);
        const std::uint32_t count = header[0], capacity = header[1];
        if(count > capacity || 16 + 12 * std::uint64_t(capacity) > bytes) throw std::runtime_error("a malformed job of the file tier");
        auto* keys = reinterpret_cast<std::int32_t*>(header + 4);
        static_cast<FileTier*>(tier)->exchange(keys, keys + capacity, keys + 2 * capacity, int(count));
    });
}

int crit_file_tier_copy(void* tier, const std::int64_t* keys, int count, void* into, std::int64_t stride,
                        std::int64_t bytes, int keeps, char* error, std::uint64_t size) {
    return guarded(error, size, [&] {
        static_cast<FileTier*>(tier)->copy(keys, count, static_cast<std::uint8_t*>(into), stride, bytes, keeps != 0);
    });
}

void crit_file_tier_stats(void* tier, std::int64_t* out) { static_cast<FileTier*>(tier)->stats(out); }
void crit_file_tier_held(void* tier, std::int32_t* out) { static_cast<FileTier*>(tier)->held(out); }

}  // extern "C"
