#include "aural/common/gemm_f32.hpp"

#include "aural/common/base.hpp"
#include "aural/common/cpu.hpp"
#include "aural/common/simd.hpp"
#include "aural/common/threads.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aural {

namespace {

void gemm_scalar(const float* a, const float* b, float* c, int64_t m, int64_t n,
                 int64_t k) {
    for (int64_t i = 0; i < m; ++i) {
        float* crow = c + i * n;
        std::memset(crow, 0, static_cast<size_t>(n) * sizeof(float));
        const float* arow = a + i * k;
        for (int64_t p = 0; p < k; ++p) {
            const float av = arow[p];
            const float* brow = b + p * n;
            for (int64_t j = 0; j < n; ++j) {
                crow[j] += av * brow[j];
            }
        }
    }
}

void gemv_scalar(const float* a, const float* x, const float* bias, float* y,
                 int64_t m, int64_t k) {
    for (int64_t i = 0; i < m; ++i) {
        const float* row = a + i * k;
        float sum = 0.0f;
        for (int64_t j = 0; j < k; ++j) {
            sum += row[j] * x[j];
        }
        y[i] = sum + (bias != nullptr ? bias[i] : 0.0f);
    }
}

}  // namespace

void gemm_f32(const float* a, const float* b, float* c, int64_t m, int64_t n,
              int64_t k) {
    require(a != nullptr && b != nullptr && c != nullptr, "null GEMM buffer");
    require(m >= 0 && n >= 0 && k >= 0, "negative GEMM dimension");
    if (m == 0 || n == 0) {
        return;
    }
    if (k == 0) {
        std::memset(c, 0, static_cast<size_t>(m * n) * sizeof(float));
        return;
    }
    if (cpu_has_avx2()) {
#if defined(AURAL_HAVE_AVX2)
        gemm_f32_avx2(a, b, c, m, n, k);
#else
        gemm_scalar(a, b, c, m, n, k);
#endif
    } else {
        gemm_scalar(a, b, c, m, n, k);
    }
}

void gemv_f32(const float* a, const float* x, const float* bias, float* y,
              int64_t m, int64_t k) {
    require(a != nullptr && x != nullptr && y != nullptr, "null GEMV buffer");
    require(m >= 0 && k >= 0, "negative GEMV dimension");
    if (m == 0) {
        return;
    }
    if (cpu_has_avx2()) {
#if defined(AURAL_HAVE_AVX2)
        gemv_f32_avx2(a, x, bias, y, m, k);
#else
        gemv_scalar(a, x, bias, y, m, k);
#endif
    } else {
        gemv_scalar(a, x, bias, y, m, k);
    }
}

void gemm_f32_mt(const float* a, const float* b, float* c, int64_t m, int64_t n,
                 int64_t k) {
    const long double volume = static_cast<long double>(m) * n * k;
    ThreadPool& pool = ThreadPool::instance();
    if (m < 4 || volume < 4.0e6L || pool.workers() <= 1) {
        gemm_f32(a, b, c, m, n, k);
        return;
    }
    pool.parallel_for(m, [&](int64_t row_begin, int64_t row_end) {
        gemm_f32(a + row_begin * k, b, c + row_begin * n, row_end - row_begin,
                 n, k);
    });
}

#if defined(AURAL_HAVE_AVX2)

namespace {

AURAL_TARGET_AVX2
inline float hsum_f32x8(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

}  // namespace

AURAL_TARGET_AVX2
void gemm_f32_avx2(const float* a, const float* b, float* c, int64_t m,
                   int64_t n, int64_t k) {
    int64_t i = 0;
    for (; i + 4 <= m; i += 4) {
        int64_t j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 c0 = _mm256_setzero_ps();
            __m256 c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps();
            __m256 c3 = _mm256_setzero_ps();
            const float* a0 = a + i * k;
            const float* a1 = a + (i + 1) * k;
            const float* a2 = a + (i + 2) * k;
            const float* a3 = a + (i + 3) * k;
            for (int64_t p = 0; p < k; ++p) {
                const __m256 bv = _mm256_loadu_ps(b + p * n + j);
                c0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[p]), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[p]), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[p]), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[p]), bv, c3);
            }
            _mm256_storeu_ps(c + i * n + j, c0);
            _mm256_storeu_ps(c + (i + 1) * n + j, c1);
            _mm256_storeu_ps(c + (i + 2) * n + j, c2);
            _mm256_storeu_ps(c + (i + 3) * n + j, c3);
        }
        for (; j < n; ++j) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            float s2 = 0.0f;
            float s3 = 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                const float bv = b[p * n + j];
                s0 += a[i * k + p] * bv;
                s1 += a[(i + 1) * k + p] * bv;
                s2 += a[(i + 2) * k + p] * bv;
                s3 += a[(i + 3) * k + p] * bv;
            }
            c[i * n + j] = s0;
            c[(i + 1) * n + j] = s1;
            c[(i + 2) * n + j] = s2;
            c[(i + 3) * n + j] = s3;
        }
    }
    for (; i < m; ++i) {
        int64_t j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256 acc = _mm256_setzero_ps();
            const float* arow = a + i * k;
            for (int64_t p = 0; p < k; ++p) {
                const __m256 bv = _mm256_loadu_ps(b + p * n + j);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(arow[p]), bv, acc);
            }
            _mm256_storeu_ps(c + i * n + j, acc);
        }
        for (; j < n; ++j) {
            float sum = 0.0f;
            for (int64_t p = 0; p < k; ++p) {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = sum;
        }
    }
}

AURAL_TARGET_AVX2
void gemv_f32_avx2(const float* a, const float* x, const float* bias, float* y,
                   int64_t m, int64_t k) {
    for (int64_t i = 0; i < m; ++i) {
        const float* row = a + i * k;
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        int64_t p = 0;
        for (; p + 32 <= k; p += 32) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + p),
                                   _mm256_loadu_ps(x + p), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + p + 8),
                                   _mm256_loadu_ps(x + p + 8), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + p + 16),
                                   _mm256_loadu_ps(x + p + 16), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + p + 24),
                                   _mm256_loadu_ps(x + p + 24), acc3);
        }
        for (; p + 8 <= k; p += 8) {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + p),
                                   _mm256_loadu_ps(x + p), acc0);
        }
        float sum = hsum_f32x8(_mm256_add_ps(_mm256_add_ps(acc0, acc1),
                                             _mm256_add_ps(acc2, acc3)));
        for (; p < k; ++p) {
            sum += row[p] * x[p];
        }
        y[i] = sum + (bias != nullptr ? bias[i] : 0.0f);
    }
}
#endif  // AURAL_HAVE_AVX2

}  // namespace aural
