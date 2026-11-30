#pragma once

#include <cstdint>

namespace aural {

void gemm_f32(const float* a, const float* b, float* c, int64_t m, int64_t n,
              int64_t k);
void gemm_f32_mt(const float* a, const float* b, float* c, int64_t m, int64_t n,
                 int64_t k);
void gemv_f32(const float* a, const float* x, const float* bias, float* y,
              int64_t m, int64_t k);

#if defined(AURAL_HAVE_AVX2)
void gemm_f32_avx2(const float* a, const float* b, float* c, int64_t m,
                   int64_t n, int64_t k);
void gemv_f32_avx2(const float* a, const float* x, const float* bias, float* y,
                   int64_t m, int64_t k);
#endif

}  // namespace aural
