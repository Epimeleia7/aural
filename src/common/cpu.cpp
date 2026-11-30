#include "aural/common/cpu.hpp"

#include <cstdlib>

namespace aural {

bool cpu_has_avx2() {
#if !defined(AURAL_HAVE_AVX2)
    return false;
#else
    // Environment lookup happens once, before worker threads start.
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (std::getenv("AURAL_DISABLE_AVX2") != nullptr) {
        return false;
    }
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
#else
    return false;
#endif
#endif
}

bool cpu_has_avxvnni() {
#if !defined(AURAL_HAVE_AVXVNNI)
    return false;
#else
    // Environment lookup happens once, before worker threads start.
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (std::getenv("AURAL_DISABLE_AVXVNNI") != nullptr) {
        return false;
    }
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avxvnni");
#else
    return false;
#endif
#else
    return false;
#endif
#endif
}

bool cpu_has_avx512() {
#if !defined(AURAL_HAVE_AVX512)
    return false;
#else
    // Environment lookup happens once, before worker threads start.
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    if (std::getenv("AURAL_DISABLE_AVX512") != nullptr) {
        return false;
    }
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
    defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw");
#else
    return false;
#endif
#else
    return false;
#endif
#endif
}

}  // namespace aural
