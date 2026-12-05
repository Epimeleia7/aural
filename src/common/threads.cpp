#include "aural/common/threads.hpp"

#include "aural/common/base.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace aural {

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

namespace {

int requested_workers() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) {
        hw = 1;
    }
    // Use the logical processors reported by the OS, capped for very large
    // machines. AURAL_THREADS overrides this (for example, force 4 threads to
    // compare against whisper.cpp's default).
    int workers = static_cast<int>(std::min<unsigned>(hw, 16));
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (const char* env = std::getenv("AURAL_THREADS")) {
        char* end = nullptr;
        const long value = std::strtol(env, &end, 10);
        if (end != env && value > 0) {
            workers = static_cast<int>(value);
        }
    }
    return std::max(1, workers);
}

#if defined(_WIN32)
std::vector<DWORD_PTR> performance_affinities(int count) {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (const char* env = std::getenv("AURAL_AFFINITY");
        env != nullptr && env[0] == '0' && env[1] == '\0') {
        return {};
    }
    DWORD length = 0;
    if (GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr,
                                         &length) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
        return {};
    }
    std::vector<uint8_t> buffer(length);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                buffer.data()),
            &length)) {
        return {};
    }
    struct Core {
        BYTE efficiency = 0;
        DWORD_PTR mask = 0;
    };
    std::vector<Core> cores;
    size_t offset = 0;
    while (offset < buffer.size()) {
        const auto* info =
            reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
                buffer.data() + offset);
        if (info->Relationship == RelationProcessorCore &&
            info->Processor.GroupCount > 0) {
            const GROUP_AFFINITY& group = info->Processor.GroupMask[0];
            if (group.Group == 0 && group.Mask != 0) {
                DWORD_PTR lowest = group.Mask & (~group.Mask + 1);
                cores.push_back({info->Processor.EfficiencyClass, lowest});
            }
        }
        require(info->Size > 0, "invalid processor topology entry");
        offset += info->Size;
    }
    std::sort(cores.begin(), cores.end(), [](const Core& a, const Core& b) {
        if (a.efficiency != b.efficiency) {
            return a.efficiency > b.efficiency;
        }
        return a.mask < b.mask;
    });
    std::vector<DWORD_PTR> result;
    for (int i = 0; i < count && i < static_cast<int>(cores.size()); ++i) {
        result.push_back(cores[static_cast<size_t>(i)].mask);
    }
    return result;
}
#else
std::vector<unsigned long> performance_affinities(int count) {
    (void)count;
    return {};
}
#endif

}  // namespace

struct ThreadPool::Impl {
#if defined(_WIN32)
    using AffinityMask = DWORD_PTR;
#else
    using AffinityMask = unsigned long;
#endif
    int count = 1;
    std::vector<std::thread> threads;
    std::vector<AffinityMask> affinity;
    std::mutex mutex;
    std::condition_variable work_cv;
    std::condition_variable done_cv;
    std::deque<std::function<void()>> tasks;
    size_t pending = 0;
    bool stopping = false;
    std::exception_ptr error;

    void worker(int index) {
#if defined(_WIN32)
        if (index < static_cast<int>(affinity.size())) {
            SetThreadAffinityMask(GetCurrentThread(),
                                  affinity[static_cast<size_t>(index)]);
        }
#else
        (void)index;
#endif
        while (true) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work_cv.wait(lock, [&] { return stopping || !tasks.empty(); });
                if (stopping && tasks.empty()) {
                    return;
                }
                task = std::move(tasks.front());
                tasks.pop_front();
            }
            try {
                task();
            } catch (...) {
                std::scoped_lock lock(mutex);
                if (!error) {
                    error = std::current_exception();
                }
            }
            {
                std::scoped_lock lock(mutex);
                if (pending > 0) {
                    --pending;
                }
                if (pending == 0) {
                    done_cv.notify_all();
                }
            }
        }
    }
};

ThreadPool::ThreadPool() : impl_(new Impl()) {
    impl_->count = requested_workers();
    if (impl_->count <= 1) {
        impl_->count = 1;
        return;
    }
#if defined(_WIN32)
    impl_->affinity = performance_affinities(impl_->count);
#else
    impl_->affinity = performance_affinities(impl_->count);
#endif
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (std::getenv("AURAL_DEBUG_THREADS") != nullptr) {
        std::fprintf(stderr, "thread_pool workers=%d affinity=", impl_->count);
        for (size_t i = 0; i < impl_->affinity.size(); ++i) {
            std::fprintf(stderr, "%s0x%llx", i == 0 ? "" : ",",
                         static_cast<unsigned long long>(impl_->affinity[i]));
        }
        std::fprintf(stderr, "\n");
    }
    impl_->threads.reserve(static_cast<size_t>(impl_->count));
    for (int i = 0; i < impl_->count; ++i) {
        impl_->threads.emplace_back([this, i] { impl_->worker(i); });
    }
}

ThreadPool::~ThreadPool() {
    if (impl_ == nullptr) {
        return;
    }
    {
        std::scoped_lock lock(impl_->mutex);
        impl_->stopping = true;
    }
    impl_->work_cv.notify_all();
    for (std::thread& thread : impl_->threads) {
        if (thread.joinable()) {
            thread.join();
        }
    }
    delete impl_;
}

ThreadPool& ThreadPool::instance() {
    static ThreadPool pool;
    return pool;
}

int ThreadPool::workers() const {
    return impl_ != nullptr ? impl_->count : 1;
}

void ThreadPool::parallel_for(
    int64_t total, const std::function<void(int64_t begin, int64_t end)>& fn) {
    if (total <= 0) {
        return;
    }
    if (impl_ == nullptr || impl_->count <= 1 || total < 2) {
        fn(0, total);
        return;
    }
    // Queue several chunks per worker instead of one big static partition.
    // Workers pull the next chunk as they finish, which balances P-cores and
    // E-cores on hybrid CPUs instead of leaving fast cores idle at the tail.
    const int64_t max_chunks = static_cast<int64_t>(impl_->count) * 4;
    const int chunks = static_cast<int>(std::min<int64_t>(total, max_chunks));
    {
        std::scoped_lock lock(impl_->mutex);
        impl_->error = nullptr;
        impl_->pending += static_cast<size_t>(chunks);
        for (int i = 0; i < chunks; ++i) {
            const int64_t begin = total * i / chunks;
            const int64_t end = total * (i + 1) / chunks;
            impl_->tasks.emplace_back([fn, begin, end] { fn(begin, end); });
        }
    }
    impl_->work_cv.notify_all();
    std::unique_lock<std::mutex> lock(impl_->mutex);
    impl_->done_cv.wait(lock, [&] { return impl_->pending == 0; });
    if (impl_->error) {
        std::rethrow_exception(impl_->error);
    }
}

}  // namespace aural
