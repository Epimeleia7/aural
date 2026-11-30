#pragma once

#include "aural/common/tensor.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace aural {

constexpr int64_t kQuantBlock = 128;

struct QuantizedMatrix {
    int64_t rows = 0;
    int64_t cols = 0;
    const int8_t* data = nullptr;
    const float* scales = nullptr;
    int64_t block = kQuantBlock;

    int64_t blocks_per_row() const { return (cols + block - 1) / block; }
    bool valid() const {
        return rows > 0 && cols > 0 && block >= 32 && block % 32 == 0 &&
               data != nullptr && scales != nullptr;
    }
};

struct QuantizedActivation {
    int64_t rows = 0;
    int64_t cols = 0;
    std::vector<int8_t> data;
    std::vector<float> scales;
    std::vector<int32_t> block_sums;
    int64_t block = kQuantBlock;
};

struct QuantizedRows {
    std::vector<int8_t> data;
    std::vector<float> scales;
};

QuantizedRows quantize_q8(const float* values, int64_t rows, int64_t cols,
                          int64_t block = kQuantBlock);
QuantizedActivation quantize_activation(const float* values, int64_t rows,
                                        int64_t cols,
                                        int64_t block = kQuantBlock);
void dequantize_q8(const QuantizedRows& q, int64_t rows, int64_t cols,
                   float* out, int64_t block = kQuantBlock);
Tensor dequantize_q8(const QuantizedMatrix& weights);

}  // namespace aural
