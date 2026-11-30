#pragma once

#include <cstdint>
#include <functional>

namespace aural {

// Small persistent worker pool used by the hot GEMM/GEMV paths. On Windows the
// workers are pinned to distinct performance cores when topology information is
// available; set AURAL_AFFINITY=0 to disable pinning. The default worker count
// is min(hardware_concurrency, 16); set AURAL_THREADS to override it.
class ThreadPool {
public:
    static ThreadPool& instance();

    int workers() const;
    void
    parallel_for(int64_t total,
                 const std::function<void(int64_t begin, int64_t end)>& fn);

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

private:
    ThreadPool();
    ~ThreadPool();

    struct Impl;
    Impl* impl_;
};

}  // namespace aural
