#pragma once

#if (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
     defined(_M_IX86)) &&                                           \
    (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AURAL_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define AURAL_TARGET_AVXVNNI __attribute__((target("avx2,fma,avxvnni")))
#define AURAL_TARGET_AVX512 __attribute__((target("avx512f,avx512bw")))
#else
#define AURAL_TARGET_AVX2
#define AURAL_TARGET_AVXVNNI
#define AURAL_TARGET_AVX512
#endif
