#pragma once

#include "aural/common/quant.hpp"

#include <cstdint>

namespace aural {

Tensor matmul_q8(const Tensor& x, const QuantizedMatrix& weights);
// Produces [out_features, rows] (channel-major) from x [rows, in_features].
Tensor matmul_q8_tn(const Tensor& x, const QuantizedMatrix& weights);
Tensor matmul_q8_tn_prequantized(const QuantizedActivation& activation,
                                 const QuantizedMatrix& weights);
void matmul_q8_scalar(const int8_t* a, const float* a_scales, const int8_t* b,
                      const float* b_scales, int64_t m, int64_t n, int64_t k,
                      int64_t block, float* out);

#if defined(AURAL_HAVE_AVX2)
void matmul_q8_avx2(const int8_t* a, const float* a_scales, const int8_t* b,
                    const float* b_scales, int64_t m, int64_t n, int64_t k,
                    int64_t block, float* out);
#endif

#if defined(AURAL_HAVE_AVXVNNI)
void matmul_q8_tn_avxvnni(const int8_t* a, const float* a_scales,
                          const int32_t* a_block_sums, const int8_t* b,
                          const float* b_scales, int64_t m, int64_t n,
                          int64_t k, int64_t block, float* out);
void matmul_q8_avxvnni(const int8_t* a, const float* a_scales,
                       const int32_t* a_block_sums, const int8_t* b,
                       const float* b_scales, int64_t m, int64_t n, int64_t k,
                       int64_t block, float* out);
#endif

#if defined(AURAL_HAVE_AVX512)
void matmul_q8_avx512(const int8_t* a, const float* a_scales, const int8_t* b,
                      const float* b_scales, int64_t m, int64_t n, int64_t k,
                      int64_t block, float* out);
#endif

}  // namespace aural
