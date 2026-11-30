#include "aural/common/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace aural {

namespace {

int8_t quantize_value(float value, float inv_scale, float scale) {
    if (scale == 0.0f) {
        return 0;
    }
    const long q =
        std::lrint(static_cast<double>(value) * static_cast<double>(inv_scale));
    return static_cast<int8_t>(std::max<long>(-127, std::min<long>(127, q)));
}

float block_scale(const float* values, int64_t count) {
    float amax = 0.0f;
    for (int64_t i = 0; i < count; ++i) {
        amax = std::max(amax, std::fabs(values[i]));
    }
    return amax > 0.0f ? amax / 127.0f : 1.0f;
}

}  // namespace

QuantizedRows quantize_q8(const float* values, int64_t rows, int64_t cols,
                          int64_t block) {
    require(block > 0, "quantization block size must be positive");
    require(rows >= 0 && cols >= 0, "negative quantization shape");
    const int64_t blocks_per_row = (cols + block - 1) / block;
    const int64_t total = checked_mul(rows, cols);
    QuantizedRows result;
    result.data.resize(static_cast<size_t>(total));
    result.scales.resize(
        static_cast<size_t>(checked_mul(rows, blocks_per_row)));
    if (total == 0) {
        return result;
    }
    require(values != nullptr, "null quantization input");
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = values + r * cols;
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const int64_t begin = b * block;
            const int64_t count = std::min(block, cols - begin);
            const float scale = block_scale(row + begin, count);
            const float inv_scale = 1.0f / scale;
            result.scales[static_cast<size_t>(r * blocks_per_row + b)] = scale;
            for (int64_t i = 0; i < count; ++i) {
                result.data[static_cast<size_t>(r * cols + begin + i)] =
                    quantize_value(row[begin + i], inv_scale, scale);
            }
        }
    }
    return result;
}

QuantizedActivation quantize_activation(const float* values, int64_t rows,
                                        int64_t cols, int64_t block) {
    QuantizedRows q = quantize_q8(values, rows, cols, block);
    QuantizedActivation result;
    result.rows = rows;
    result.cols = cols;
    result.block = block;
    result.data = std::move(q.data);
    result.scales = std::move(q.scales);
    const int64_t blocks_per_row = (cols + block - 1) / block;
    result.block_sums.resize(
        static_cast<size_t>(checked_mul(rows, blocks_per_row)), 0);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const int64_t begin = b * block;
            const int64_t count = std::min(block, cols - begin);
            int32_t sum = 0;
            for (int64_t i = 0; i < count; ++i) {
                sum += result.data[static_cast<size_t>(r * cols + begin + i)];
            }
            result.block_sums[static_cast<size_t>(r * blocks_per_row + b)] =
                sum;
        }
    }
    return result;
}

void dequantize_q8(const QuantizedRows& q, int64_t rows, int64_t cols,
                   float* out, int64_t block) {
    require(block > 0, "quantization block size must be positive");
    require(rows >= 0 && cols >= 0, "negative dequantization shape");
    const int64_t blocks_per_row = (cols + block - 1) / block;
    require(static_cast<int64_t>(q.data.size()) == rows * cols,
            "quantized value count mismatch");
    require(static_cast<int64_t>(q.scales.size()) == rows * blocks_per_row,
            "quantized scale count mismatch");
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < blocks_per_row; ++b) {
            const float scale =
                q.scales[static_cast<size_t>(r * blocks_per_row + b)];
            const int64_t begin = b * block;
            const int64_t count = std::min(block, cols - begin);
            for (int64_t i = 0; i < count; ++i) {
                out[r * cols + begin + i] =
                    static_cast<float>(
                        q.data[static_cast<size_t>(r * cols + begin + i)]) *
                    scale;
            }
        }
    }
}

Tensor dequantize_q8(const QuantizedMatrix& weights) {
    require(weights.valid(), "invalid quantized weight matrix");
    Tensor out({weights.rows, weights.cols}, 0.0f);
    const int64_t bpr = weights.blocks_per_row();
    for (int64_t r = 0; r < weights.rows; ++r) {
        const float* scales = weights.scales + r * bpr;
        const int8_t* row = weights.data + r * weights.cols;
        float* dst = out.data() + r * weights.cols;
        for (int64_t b = 0; b < bpr; ++b) {
            const int64_t begin = b * weights.block;
            const int64_t count = std::min(weights.block, weights.cols - begin);
            const float scale = scales[b];
            for (int64_t i = 0; i < count; ++i) {
                dst[begin + i] = static_cast<float>(row[begin + i]) * scale;
            }
        }
    }
    return out;
}

}  // namespace aural
