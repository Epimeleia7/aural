#include "aural/common/gemm_q8.hpp"

#include "aural/common/cpu.hpp"
#include "aural/common/simd.hpp"
#include "aural/common/threads.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace aural {

void matmul_q8_scalar(const int8_t* a, const float* a_scales, const int8_t* b,
                      const float* b_scales, int64_t m, int64_t n, int64_t k,
                      int64_t block, float* out) {
    const int64_t blocks_per_row = (k + block - 1) / block;
    for (int64_t row = 0; row < m; ++row) {
        const int8_t* a_row = a + row * k;
        const float* as_row = a_scales + row * blocks_per_row;
        for (int64_t col = 0; col < n; ++col) {
            const int8_t* b_row = b + col * k;
            const float* bs_row = b_scales + col * blocks_per_row;
            float sum = 0.0f;
            for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
                const int64_t begin = bi * block;
                const int64_t count = std::min(block, k - begin);
                int32_t idot = 0;
                for (int64_t i = 0; i < count; ++i) {
                    idot += static_cast<int32_t>(a_row[begin + i]) *
                            static_cast<int32_t>(b_row[begin + i]);
                }
                sum += static_cast<float>(idot) * as_row[bi] * bs_row[bi];
            }
            out[row * n + col] = sum;
        }
    }
}

Tensor matmul_q8(const Tensor& x, const QuantizedMatrix& weights) {
    require(weights.valid(), "invalid quantized weight matrix");
    require(weights.block >= 32 && weights.block % 32 == 0,
            "unsupported quantization block size");
    require(x.rank() >= 1, "quantized matmul needs at least one dimension");
    const int64_t cols = x.size(x.rank() - 1);
    require(cols == weights.cols, "quantized matmul dimension mismatch");
    require(cols > 0 && weights.rows > 0, "empty quantized matmul");

    Tensor input = x.is_contiguous() ? x : x.contiguous();
    const int64_t rows = input.numel() / cols;
    QuantizedActivation a =
        quantize_activation(input.data(), rows, cols, weights.block);

    Shape out_shape = input.shape();
    require(!out_shape.empty(), "quantized matmul empty shape");
    out_shape.back() = weights.rows;
    Tensor out(out_shape, 0.0f);
    const int64_t m = rows;
    const int64_t n = weights.rows;
    const int64_t k = cols;

    const int64_t blocks_per_row = (k + weights.block - 1) / weights.block;
    enum class Kernel { Scalar, Avx2, AvxVnni, Avx512 };
    Kernel kernel = Kernel::Scalar;
    if (cpu_has_avx512()) {
        kernel = Kernel::Avx512;
    } else if (cpu_has_avxvnni()) {
        kernel = Kernel::AvxVnni;
    } else if (cpu_has_avx2()) {
        kernel = Kernel::Avx2;
    }
    auto run_range = [&](int64_t row_begin, int64_t row_end) {
        const int64_t count = row_end - row_begin;
        if (count <= 0) {
            return;
        }
        const int8_t* a_ptr = a.data.data() + row_begin * k;
        const float* as_ptr = a.scales.data() + row_begin * blocks_per_row;
        const int32_t* sums_ptr =
            a.block_sums.data() + row_begin * blocks_per_row;
        float* out_ptr = out.data() + row_begin * n;
        switch (kernel) {
        case Kernel::Avx512:
#if defined(AURAL_HAVE_AVX512)
            matmul_q8_avx512(a_ptr, as_ptr, weights.data, weights.scales, count,
                             n, k, weights.block, out_ptr);
#else
            matmul_q8_scalar(a_ptr, as_ptr, weights.data, weights.scales, count,
                             n, k, weights.block, out_ptr);
#endif
            break;
        case Kernel::AvxVnni:
#if defined(AURAL_HAVE_AVXVNNI)
            matmul_q8_avxvnni(a_ptr, as_ptr, sums_ptr, weights.data,
                              weights.scales, count, n, k, weights.block,
                              out_ptr);
#else
            matmul_q8_scalar(a_ptr, as_ptr, weights.data, weights.scales, count,
                             n, k, weights.block, out_ptr);
#endif
            break;
        case Kernel::Avx2:
#if defined(AURAL_HAVE_AVX2)
            matmul_q8_avx2(a_ptr, as_ptr, weights.data, weights.scales, count,
                           n, k, weights.block, out_ptr);
#else
            matmul_q8_scalar(a_ptr, as_ptr, weights.data, weights.scales, count,
                             n, k, weights.block, out_ptr);
#endif
            break;
        case Kernel::Scalar:
            matmul_q8_scalar(a_ptr, as_ptr, weights.data, weights.scales, count,
                             n, k, weights.block, out_ptr);
            break;
        }
    };

    ThreadPool& pool = ThreadPool::instance();
    if (m >= 4 && static_cast<long double>(m) * n * k >= 4.0e6L &&
        pool.workers() > 1) {
        pool.parallel_for(m, run_range);
    } else {
        run_range(0, m);
    }
    return out;
}

Tensor matmul_q8_tn_prequantized(const QuantizedActivation& activation,
                                 const QuantizedMatrix& weights) {
    require(activation.rows > 0 && activation.cols > 0,
            "empty quantized activation");
    require(weights.valid(), "invalid quantized weight matrix");
    require(activation.cols == weights.cols,
            "quantized channel-major matmul dimension mismatch");
    require(static_cast<int64_t>(activation.data.size()) ==
                activation.rows * activation.cols,
            "quantized activation data size mismatch");
    const int64_t m = activation.rows;
    const int64_t n = weights.rows;
    const int64_t k = weights.cols;
    const int64_t bpr = (k + weights.block - 1) / weights.block;
    Tensor out({n, m}, 0.0f);

    if (cpu_has_avxvnni()) {
#if defined(AURAL_HAVE_AVXVNNI)
        auto run_range = [&](int64_t begin, int64_t end) {
            const int64_t count = end - begin;
            if (count <= 0) {
                return;
            }
            matmul_q8_tn_avxvnni(
                activation.data.data(), activation.scales.data(),
                activation.block_sums.data(), weights.data + begin * k,
                weights.scales + begin * bpr, m, count, k, weights.block,
                out.data() + begin * m);
        };
        ThreadPool& pool = ThreadPool::instance();
        if (n >= 4 && static_cast<long double>(m) * n * k >= 4.0e6L &&
            pool.workers() > 1) {
            pool.parallel_for(n, run_range);
        } else {
            run_range(0, n);
        }
        return out;
#else
        // fall through to scalar
#endif
    }

    for (int64_t col = 0; col < n; ++col) {
        const int8_t* brow = weights.data + col * k;
        const float* bsc = weights.scales + col * bpr;
        for (int64_t row = 0; row < m; ++row) {
            float sum = 0.0f;
            for (int64_t bi = 0; bi < bpr; ++bi) {
                const int64_t begin = bi * weights.block;
                const int64_t count = std::min(weights.block, k - begin);
                int32_t dot = 0;
                for (int64_t i = 0; i < count; ++i) {
                    dot += static_cast<int32_t>(
                               activation.data[static_cast<size_t>(
                                   row * k + begin + i)]) *
                           static_cast<int32_t>(brow[begin + i]);
                }
                sum += static_cast<float>(dot) * bsc[bi] *
                       activation.scales[static_cast<size_t>(row * bpr + bi)];
            }
            out.data()[col * m + row] = sum;
        }
    }
    return out;
}

Tensor matmul_q8_tn(const Tensor& x, const QuantizedMatrix& weights) {
    require(weights.valid(), "invalid quantized weight matrix");
    require(x.rank() >= 1, "quantized matmul needs at least one dimension");
    const int64_t cols = x.size(x.rank() - 1);
    require(cols == weights.cols, "quantized matmul dimension mismatch");
    Tensor input = x.is_contiguous() ? x : x.contiguous();
    const int64_t rows = input.numel() / cols;
    QuantizedActivation activation =
        quantize_activation(input.data(), rows, cols, weights.block);
    return matmul_q8_tn_prequantized(activation, weights);
}

#if defined(AURAL_HAVE_AVX2)

namespace {

AURAL_TARGET_AVX2
inline int32_t hsum_i32x8(__m256i v) {
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3] + lanes[4] + lanes[5] +
           lanes[6] + lanes[7];
}

AURAL_TARGET_AVX2
inline int32_t dot_i8_avx2(const int8_t* a, const int8_t* b, int64_t count) {
    __m256i acc = _mm256_setzero_si256();
    int64_t i = 0;
    for (; i + 16 <= count; i += 16) {
        const __m128i a8 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i));
        const __m128i b8 =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + i));
        const __m256i a16 = _mm256_cvtepi8_epi16(a8);
        const __m256i b16 = _mm256_cvtepi8_epi16(b8);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(a16, b16));
    }
    int32_t result = hsum_i32x8(acc);
    for (; i < count; ++i) {
        result += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return result;
}

}  // namespace

AURAL_TARGET_AVX2
void matmul_q8_avx2(const int8_t* a, const float* a_scales, const int8_t* b,
                    const float* b_scales, int64_t m, int64_t n, int64_t k,
                    int64_t block, float* out) {
    const int64_t blocks_per_row = (k + block - 1) / block;
    for (int64_t row = 0; row < m; ++row) {
        const int8_t* a_row = a + row * k;
        const float* as_row = a_scales + row * blocks_per_row;
        for (int64_t col = 0; col < n; ++col) {
            const int8_t* b_row = b + col * k;
            const float* bs_row = b_scales + col * blocks_per_row;
            float sum = 0.0f;
            for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
                const int64_t begin = bi * block;
                const int64_t count = std::min(block, k - begin);
                const int32_t idot =
                    dot_i8_avx2(a_row + begin, b_row + begin, count);
                sum += static_cast<float>(idot) * as_row[bi] * bs_row[bi];
            }
            out[row * n + col] = sum;
        }
    }
}
#endif  // AURAL_HAVE_AVX2

#if defined(AURAL_HAVE_AVX512)

namespace {

AURAL_TARGET_AVX512
inline int32_t hsum_i32x16(__m512i v) {
    alignas(64) int32_t lanes[16];
    _mm512_store_si512(reinterpret_cast<void*>(lanes), v);
    int32_t result = 0;
    for (int32_t lane : lanes) {
        result += lane;
    }
    return result;
}

AURAL_TARGET_AVX512
inline int32_t dot_i8_avx512(const int8_t* a, const int8_t* b, int64_t count) {
    __m512i acc = _mm512_setzero_si512();
    int64_t i = 0;
    for (; i + 32 <= count; i += 32) {
        const __m256i a8 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i b8 =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m512i a16 = _mm512_cvtepi8_epi16(a8);
        const __m512i b16 = _mm512_cvtepi8_epi16(b8);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(a16, b16));
    }
    int32_t result = hsum_i32x16(acc);
    for (; i < count; ++i) {
        result += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return result;
}

}  // namespace

AURAL_TARGET_AVX512
void matmul_q8_avx512(const int8_t* a, const float* a_scales, const int8_t* b,
                      const float* b_scales, int64_t m, int64_t n, int64_t k,
                      int64_t block, float* out) {
    const int64_t blocks_per_row = (k + block - 1) / block;
    for (int64_t row = 0; row < m; ++row) {
        const int8_t* a_row = a + row * k;
        const float* as_row = a_scales + row * blocks_per_row;
        for (int64_t col = 0; col < n; ++col) {
            const int8_t* b_row = b + col * k;
            const float* bs_row = b_scales + col * blocks_per_row;
            float sum = 0.0f;
            for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
                const int64_t begin = bi * block;
                const int64_t count = std::min(block, k - begin);
                const int32_t idot =
                    dot_i8_avx512(a_row + begin, b_row + begin, count);
                sum += static_cast<float>(idot) * as_row[bi] * bs_row[bi];
            }
            out[row * n + col] = sum;
        }
    }
}
#endif  // AURAL_HAVE_AVX512

#if defined(AURAL_HAVE_AVXVNNI)

namespace {

AURAL_TARGET_AVX2
inline float hsum_f32x8_vnni(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

// VPDPBUSD computes unsigned * signed. We reinterpret the weights as unsigned
// (b + 128), then compensate with 128 * sum(activations). The correction is
// tracked as a scalar per block, so the hot loop needs no horizontal reduction:
// all block dot products accumulate in eight float lanes and are reduced once
// per output element.
AURAL_TARGET_AVXVNNI
void dot_blocks_vnni(const int8_t* a, const int8_t* b, int64_t k,
                     const float* a_scales, const int32_t* a_block_sums,
                     const float* b_scales, int64_t block, float* result) {
    const __m256i sign_bit = _mm256_set1_epi8(static_cast<char>(0x80));
    __m256 float_acc = _mm256_setzero_ps();
    float correction = 0.0f;
    float scalar_total = 0.0f;
    const int64_t blocks_per_row = (k + block - 1) / block;

    for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
        const int64_t begin = bi * block;
        const int64_t count = std::min(block, k - begin);
        const float scale = a_scales[bi] * b_scales[bi];
        if (count % 32 == 0 && count >= 32) {
            __m256i int_acc = _mm256_setzero_si256();
            for (int64_t j = 0; j < count; j += 32) {
                const __m256i av = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(a + begin + j));
                const __m256i bv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(b + begin + j));
                const __m256i biased = _mm256_xor_si256(bv, sign_bit);
                int_acc = _mm256_dpbusd_epi32(int_acc, biased, av);
            }
            const __m256 biased_dot = _mm256_cvtepi32_ps(int_acc);
            float_acc =
                _mm256_fmadd_ps(biased_dot, _mm256_set1_ps(scale), float_acc);
            correction += 128.0f * static_cast<float>(a_block_sums[bi]) * scale;
        } else {
            int32_t dot = 0;
            for (int64_t i = 0; i < count; ++i) {
                dot += static_cast<int32_t>(a[begin + i]) *
                       static_cast<int32_t>(b[begin + i]);
            }
            scalar_total += static_cast<float>(dot) * scale;
        }
    }
    *result = hsum_f32x8_vnni(float_acc) + scalar_total - correction;
}

}  // namespace

AURAL_TARGET_AVXVNNI
void matmul_q8_avxvnni(const int8_t* a, const float* a_scales,
                       const int32_t* a_block_sums, const int8_t* b,
                       const float* b_scales, int64_t m, int64_t n, int64_t k,
                       int64_t block, float* out) {
    const int64_t blocks_per_row = (k + block - 1) / block;
    for (int64_t row = 0; row < m; ++row) {
        const int8_t* a_row = a + row * k;
        const float* as_row = a_scales + row * blocks_per_row;
        const int32_t* asum_row = a_block_sums + row * blocks_per_row;
        for (int64_t col = 0; col < n; ++col) {
            const int8_t* b_row = b + col * k;
            const float* bs_row = b_scales + col * blocks_per_row;
            dot_blocks_vnni(a_row, b_row, k, as_row, asum_row, bs_row, block,
                            &out[row * n + col]);
        }
    }
}

AURAL_TARGET_AVXVNNI
void matmul_q8_tn_avxvnni(const int8_t* a, const float* a_scales,
                          const int32_t* a_block_sums, const int8_t* b,
                          const float* b_scales, int64_t m, int64_t n,
                          int64_t k, int64_t block, float* out) {
    const int64_t blocks_per_row = (k + block - 1) / block;
    const __m256i sign_bit = _mm256_set1_epi8(static_cast<char>(0x80));
    for (int64_t col = 0; col < n; ++col) {
        const int8_t* brow = b + col * k;
        const float* bsc = b_scales + col * blocks_per_row;
        float* dst = out + col * m;
        int64_t row = 0;
        for (; row + 4 <= m; row += 4) {
            __m256 facc0 = _mm256_setzero_ps();
            __m256 facc1 = _mm256_setzero_ps();
            __m256 facc2 = _mm256_setzero_ps();
            __m256 facc3 = _mm256_setzero_ps();
            float corr0 = 0.0f;
            float corr1 = 0.0f;
            float corr2 = 0.0f;
            float corr3 = 0.0f;
            float tail0 = 0.0f;
            float tail1 = 0.0f;
            float tail2 = 0.0f;
            float tail3 = 0.0f;
            for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
                const int64_t begin = bi * block;
                const int64_t count = std::min(block, k - begin);
                const float ws = bsc[bi];
                if (count >= 32 && count % 32 == 0) {
                    __m256i int0 = _mm256_setzero_si256();
                    __m256i int1 = _mm256_setzero_si256();
                    __m256i int2 = _mm256_setzero_si256();
                    __m256i int3 = _mm256_setzero_si256();
                    for (int64_t j = 0; j < count; j += 32) {
                        const __m256i wv = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(brow + begin + j));
                        const __m256i wb = _mm256_xor_si256(wv, sign_bit);
                        const int8_t* a0 = a + (row + 0) * k + begin + j;
                        const int8_t* a1 = a + (row + 1) * k + begin + j;
                        const int8_t* a2 = a + (row + 2) * k + begin + j;
                        const int8_t* a3 = a + (row + 3) * k + begin + j;
                        int0 = _mm256_dpbusd_epi32(
                            int0, wb,
                            _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(a0)));
                        int1 = _mm256_dpbusd_epi32(
                            int1, wb,
                            _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(a1)));
                        int2 = _mm256_dpbusd_epi32(
                            int2, wb,
                            _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(a2)));
                        int3 = _mm256_dpbusd_epi32(
                            int3, wb,
                            _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(a3)));
                    }
                    const float s0 =
                        ws * a_scales[(row + 0) * blocks_per_row + bi];
                    const float s1 =
                        ws * a_scales[(row + 1) * blocks_per_row + bi];
                    const float s2 =
                        ws * a_scales[(row + 2) * blocks_per_row + bi];
                    const float s3 =
                        ws * a_scales[(row + 3) * blocks_per_row + bi];
                    facc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(int0),
                                            _mm256_set1_ps(s0), facc0);
                    facc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(int1),
                                            _mm256_set1_ps(s1), facc1);
                    facc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(int2),
                                            _mm256_set1_ps(s2), facc2);
                    facc3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(int3),
                                            _mm256_set1_ps(s3), facc3);
                    corr0 +=
                        128.0f *
                        static_cast<float>(
                            a_block_sums[(row + 0) * blocks_per_row + bi]) *
                        s0;
                    corr1 +=
                        128.0f *
                        static_cast<float>(
                            a_block_sums[(row + 1) * blocks_per_row + bi]) *
                        s1;
                    corr2 +=
                        128.0f *
                        static_cast<float>(
                            a_block_sums[(row + 2) * blocks_per_row + bi]) *
                        s2;
                    corr3 +=
                        128.0f *
                        static_cast<float>(
                            a_block_sums[(row + 3) * blocks_per_row + bi]) *
                        s3;
                } else {
                    int32_t dot0 = 0;
                    int32_t dot1 = 0;
                    int32_t dot2 = 0;
                    int32_t dot3 = 0;
                    for (int64_t i = 0; i < count; ++i) {
                        // NOLINTNEXTLINE(bugprone-signed-char-misuse,cert-str34-c)
                        const int32_t w = brow[begin + i];
                        dot0 +=
                            static_cast<int32_t>(a[(row + 0) * k + begin + i]) *
                            w;
                        dot1 +=
                            static_cast<int32_t>(a[(row + 1) * k + begin + i]) *
                            w;
                        dot2 +=
                            static_cast<int32_t>(a[(row + 2) * k + begin + i]) *
                            w;
                        dot3 +=
                            static_cast<int32_t>(a[(row + 3) * k + begin + i]) *
                            w;
                    }
                    tail0 += static_cast<float>(dot0) * ws *
                             a_scales[(row + 0) * blocks_per_row + bi];
                    tail1 += static_cast<float>(dot1) * ws *
                             a_scales[(row + 1) * blocks_per_row + bi];
                    tail2 += static_cast<float>(dot2) * ws *
                             a_scales[(row + 2) * blocks_per_row + bi];
                    tail3 += static_cast<float>(dot3) * ws *
                             a_scales[(row + 3) * blocks_per_row + bi];
                }
            }
            dst[row + 0] = hsum_f32x8_vnni(facc0) + tail0 - corr0;
            dst[row + 1] = hsum_f32x8_vnni(facc1) + tail1 - corr1;
            dst[row + 2] = hsum_f32x8_vnni(facc2) + tail2 - corr2;
            dst[row + 3] = hsum_f32x8_vnni(facc3) + tail3 - corr3;
        }
        for (; row < m; ++row) {
            float sum = 0.0f;
            for (int64_t bi = 0; bi < blocks_per_row; ++bi) {
                const int64_t begin = bi * block;
                const int64_t count = std::min(block, k - begin);
                int32_t dot = 0;
                for (int64_t i = 0; i < count; ++i) {
                    dot += static_cast<int32_t>(a[row * k + begin + i]) *
                           static_cast<int32_t>(brow[begin + i]);
                }
                sum += static_cast<float>(dot) * bsc[bi] *
                       a_scales[row * blocks_per_row + bi];
            }
            dst[row] = sum;
        }
    }
}
#endif  // AURAL_HAVE_AVXVNNI

}  // namespace aural
