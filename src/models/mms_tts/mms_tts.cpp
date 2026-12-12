#include "aural/models/mms_tts/mms_tts.hpp"

#include "aural/common/audio.hpp"
#include "aural/common/json.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aural::mms_tts {

namespace {

constexpr int kUpsampleRates[4] = {8, 8, 2, 2};
constexpr int kUpsampleKernels[4] = {16, 16, 4, 4};
constexpr int kResblockKernels[3] = {3, 7, 11};
constexpr int kResblockDilations[3] = {1, 3, 5};
constexpr int kPriorFlows = 4;
constexpr int kWaveNetLayers = 4;
constexpr int kDurationFlows = 4;
constexpr int kDdsLayers = 3;
constexpr float kLayerNormEps = 1e-5f;

constexpr size_t to_index(int64_t value) {
    return static_cast<size_t>(value);
}

void require_shape(const Tensor& tensor, std::initializer_list<int64_t> dims,
                   const std::string& name) {
    require(tensor.shape() == Shape(dims), "unexpected shape for " + name);
}

float sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float gelu(float x) {
    return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f));
}

float leaky_relu(float x, float slope = 0.1f) {
    return x >= 0.0f ? x : slope * x;
}

float softplus(float x) {
    if (x > 20.0f) {
        return x;
    }
    return std::log1p(std::exp(x));
}

void softmax(const float* logits, int count, float* output) {
    float maximum = logits[0];
    for (int i = 1; i < count; ++i) {
        maximum = std::max(maximum, logits[i]);
    }
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        output[i] = std::exp(logits[i] - maximum);
        sum += output[i];
    }
    const float inverse = 1.0f / sum;
    for (int i = 0; i < count; ++i) {
        output[i] *= inverse;
    }
}

// ---------------------------------------------------------------------------
// Dense layers
// ---------------------------------------------------------------------------

struct Linear {
    int in = 0;
    int out = 0;
    std::vector<float> weight;  // [in, out] (transposed for GEMM)
    std::vector<float> bias;    // [out]

    void forward(const float* x, int rows, float* y) const {
        gemm_f32(x, weight.data(), y, rows, out, in);
        for (int row = 0; row < rows; ++row) {
            float* row_out = y + static_cast<int64_t>(row) * out;
            for (int column = 0; column < out; ++column) {
                row_out[column] += bias[static_cast<size_t>(column)];
            }
        }
    }
};

struct LayerNorm {
    int size = 0;
    Tensor weight;
    Tensor bias;

    void forward_rows(const float* x, int rows, float* y) const {
        for (int row = 0; row < rows; ++row) {
            const float* src = x + static_cast<int64_t>(row) * size;
            float* dst = y + static_cast<int64_t>(row) * size;
            double mean = 0.0;
            for (int i = 0; i < size; ++i) {
                mean += static_cast<double>(src[i]);
            }
            mean /= static_cast<double>(size);
            double variance = 0.0;
            for (int i = 0; i < size; ++i) {
                const double delta = static_cast<double>(src[i]) - mean;
                variance += delta * delta;
            }
            variance /= static_cast<double>(size);
            const float inverse_std =
                1.0f / std::sqrt(static_cast<float>(variance) + kLayerNormEps);
            for (int i = 0; i < size; ++i) {
                const float normalized =
                    (src[i] - static_cast<float>(mean)) * inverse_std;
                dst[i] = normalized * weight.data()[i] + bias.data()[i];
            }
        }
    }
};

struct Conv1d {
    int in_channels = 0;
    int out_channels = 0;
    int kernel = 1;
    int stride = 1;
    int padding = 0;
    int dilation = 1;
    int groups = 1;
    Tensor weight;  // [out, in / groups, kernel]
    Tensor bias;    // [out]
    bool has_bias = false;

    int output_length(int input_length) const {
        return (input_length + 2 * padding - dilation * (kernel - 1) - 1) /
                   stride +
               1;
    }

    void forward(const float* x, int input_length, float* y,
                 std::vector<float>& scratch) const {
        const int output_length_value = output_length(input_length);
        require(output_length_value > 0, "empty convolution output");
        if (groups == 1) {
            if (kernel == 1 && stride == 1 && padding == 0) {
                gemm_f32_mt(weight.data(), x, y, out_channels, input_length,
                            in_channels);
            } else {
                const int patch_columns = in_channels * kernel;
                constexpr int kTile = 192;
                const int tile = std::min(output_length_value, kTile);
                scratch.resize(static_cast<size_t>(patch_columns) * tile);
                std::vector<float> tile_output(
                    static_cast<size_t>(out_channels) * tile);
                for (int tile_begin = 0; tile_begin < output_length_value;
                     tile_begin += tile) {
                    const int tile_length =
                        std::min(tile, output_length_value - tile_begin);
                    for (int channel = 0; channel < in_channels; ++channel) {
                        const float* channel_input =
                            x + static_cast<int64_t>(channel) * input_length;
                        for (int tap = 0; tap < kernel; ++tap) {
                            float* row =
                                scratch.data() +
                                static_cast<int64_t>(channel * kernel + tap) *
                                    tile_length;
                            const int offset = tap * dilation - padding;
                            if (stride == 1) {
                                const int base = tile_begin + offset;
                                const int start = std::max(0, -base);
                                const int end =
                                    std::min(tile_length, input_length - base);
                                if (start > 0) {
                                    std::fill(row, row + start, 0.0f);
                                }
                                if (end > start) {
                                    std::copy(channel_input + base + start,
                                              channel_input + base + end,
                                              row + start);
                                }
                                if (end < tile_length) {
                                    std::fill(row + std::max(start, end),
                                              row + tile_length, 0.0f);
                                }
                            } else {
                                for (int position = 0; position < tile_length;
                                     ++position) {
                                    const int source =
                                        (tile_begin + position) * stride +
                                        offset;
                                    row[position] =
                                        (source >= 0 && source < input_length)
                                            ? channel_input[source]
                                            : 0.0f;
                                }
                            }
                        }
                    }
                    gemm_f32_mt(weight.data(), scratch.data(),
                                tile_output.data(), out_channels, tile_length,
                                patch_columns);
                    for (int channel = 0; channel < out_channels; ++channel) {
                        std::copy(
                            tile_output.data() +
                                static_cast<int64_t>(channel) * tile_length,
                            tile_output.data() +
                                static_cast<int64_t>(channel + 1) * tile_length,
                            y +
                                static_cast<int64_t>(channel) *
                                    output_length_value +
                                tile_begin);
                    }
                }
            }
        } else {
            for (int channel = 0; channel < out_channels; ++channel) {
                const float* channel_weight =
                    weight.data() + static_cast<int64_t>(channel) * kernel;
                const float* channel_input =
                    x + static_cast<int64_t>(channel) * input_length;
                float* channel_output =
                    y + static_cast<int64_t>(channel) * output_length_value;
                const float bias_value = has_bias ? bias.data()[channel] : 0.0f;
                for (int position = 0; position < output_length_value;
                     ++position) {
                    float sum = bias_value;
                    for (int tap = 0; tap < kernel; ++tap) {
                        const int source =
                            position * stride + tap * dilation - padding;
                        if (source >= 0 && source < input_length) {
                            sum += channel_weight[tap] * channel_input[source];
                        }
                    }
                    channel_output[position] = sum;
                }
            }
            return;
        }
        if (has_bias) {
            for (int channel = 0; channel < out_channels; ++channel) {
                float* channel_output =
                    y + static_cast<int64_t>(channel) * output_length_value;
                const float bias_value = bias.data()[channel];
                for (int position = 0; position < output_length_value;
                     ++position) {
                    channel_output[position] += bias_value;
                }
            }
        }
    }
};

struct ConvTranspose1d {
    int in_channels = 0;
    int out_channels = 0;
    int kernel = 1;
    int stride = 1;
    int padding = 0;
    Tensor weight;                         // [in, out, kernel]
    Tensor bias;                           // [out]
    std::vector<float> transposed_weight;  // [kernel, out, in]

    int output_length(int input_length) const {
        return (input_length - 1) * stride - 2 * padding + kernel;
    }

    void forward(const float* x, int input_length, float* y) const {
        const int output_length_value = output_length(input_length);
        for (int channel = 0; channel < out_channels; ++channel) {
            float* channel_output =
                y + static_cast<int64_t>(channel) * output_length_value;
            const float bias_value = bias.data()[channel];
            for (int position = 0; position < output_length_value; ++position) {
                channel_output[position] = bias_value;
            }
        }
        std::vector<float> contribution(static_cast<size_t>(out_channels) *
                                        input_length);
        const auto ceil_div = [](int value, int divisor) {
            return value >= 0 ? (value + divisor - 1) / divisor
                              : -((-value) / divisor);
        };
        for (int tap = 0; tap < kernel; ++tap) {
            const float* tap_weight =
                transposed_weight.data() +
                static_cast<int64_t>(tap) * out_channels * in_channels;
            gemm_f32_mt(tap_weight, x, contribution.data(), out_channels,
                        input_length, in_channels);
            const int delta = tap - padding;
            const int p_start = std::max(0, ceil_div(-delta, stride));
            const int p_end = std::min(
                input_length, ceil_div(output_length_value - delta, stride));
            for (int channel = 0; channel < out_channels; ++channel) {
                float* channel_output =
                    y + static_cast<int64_t>(channel) * output_length_value;
                const float* channel_contribution =
                    contribution.data() +
                    static_cast<int64_t>(channel) * input_length;
                for (int position = p_start; position < p_end; ++position) {
                    channel_output[position * stride + delta] +=
                        channel_contribution[position];
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Composed modules
// ---------------------------------------------------------------------------

struct Attention {
    Linear q;
    Linear k;
    Linear v;
    Linear out;
    Tensor rel_k;  // [1, 2*window+1, head_dim]
    Tensor rel_v;
};

struct EncoderLayer {
    Attention attention;
    LayerNorm layer_norm;
    Conv1d ff1;
    Conv1d ff2;
    LayerNorm final_layer_norm;
};

struct WaveNet {
    Conv1d in_layers[kWaveNetLayers];
    Conv1d res_skip_layers[kWaveNetLayers];
};

struct CouplingLayer {
    Conv1d conv_pre;
    Conv1d conv_post;
    WaveNet wavenet;
};

struct Dds {
    Conv1d dilated[kDdsLayers];
    Conv1d pointwise[kDdsLayers];
    LayerNorm norm1[kDdsLayers];
    LayerNorm norm2[kDdsLayers];
};

struct ConvFlow {
    Conv1d conv_pre;
    Dds dds;
    Conv1d conv_proj;
};

struct ElementwiseAffine {
    float translate[2] = {0.0f, 0.0f};
    float log_scale[2] = {0.0f, 0.0f};
};

struct DurationPredictor {
    Conv1d conv_pre;
    Dds dds;
    Conv1d conv_proj;
    ElementwiseAffine affine;
    ConvFlow flows[kDurationFlows];
};

struct HiFiResBlock {
    Conv1d convs1[3];
    Conv1d convs2[3];
};

struct Decoder {
    Conv1d conv_pre;
    ConvTranspose1d upsampler[4];
    HiFiResBlock resblocks[12];
    Conv1d conv_post;
};

// ---------------------------------------------------------------------------
// Small tensor helpers
// ---------------------------------------------------------------------------

void reverse_channels(std::vector<float>& x, int channels, int length) {
    for (int channel = 0; channel < channels / 2; ++channel) {
        float* first = x.data() + static_cast<int64_t>(channel) * length;
        float* last =
            x.data() + static_cast<int64_t>(channels - 1 - channel) * length;
        for (int i = 0; i < length; ++i) {
            std::swap(first[i], last[i]);
        }
    }
}

void transpose_to_channel_major(const std::vector<float>& x, int rows,
                                int columns, std::vector<float>& out) {
    out.resize(static_cast<size_t>(rows) * columns);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            out[static_cast<size_t>(column) * rows + row] =
                x[static_cast<size_t>(row) * columns + column];
        }
    }
}

std::vector<std::string> split_utf8(const std::string& text) {
    std::vector<std::string> characters;
    for (size_t i = 0; i < text.size();) {
        const unsigned char lead = static_cast<unsigned char>(text[i]);
        size_t length = 1;
        if ((lead & 0xe0U) == 0xc0U) {
            length = 2;
        } else if ((lead & 0xf0U) == 0xe0U) {
            length = 3;
        } else if ((lead & 0xf8U) == 0xf0U) {
            length = 4;
        }
        length = std::min(length, text.size() - i);
        characters.emplace_back(text.substr(i, length));
        i += length;
    }
    return characters;
}

std::string lowercase_ascii(const std::string& character) {
    if (character.size() == 1) {
        char value = character[0];
        if (value >= 'A' && value <= 'Z') {
            value = static_cast<char>(value - 'A' + 'a');
        }
        std::string result(1, value);
        return result;
    }
    return character;
}

void trim_spaces(std::string& text) {
    size_t begin = 0;
    while (begin < text.size() && text[begin] == ' ') {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && text[end - 1] == ' ') {
        --end;
    }
    text = text.substr(begin, end - begin);
}

// ---------------------------------------------------------------------------
// Relative attention
// ---------------------------------------------------------------------------

void build_relative_embedding(const Tensor& embedding, int length, int window,
                              int head_dim, std::vector<float>& output) {
    const int relative_length = 2 * length - 1;
    output.assign(static_cast<size_t>(relative_length) * head_dim, 0.0f);
    for (int relative = 0; relative < relative_length; ++relative) {
        const int offset = relative - (length - 1);
        if (offset < -window || offset > window) {
            continue;
        }
        const float* source =
            embedding.data() + static_cast<int64_t>(offset + window) * head_dim;
        float* destination =
            output.data() + static_cast<int64_t>(relative) * head_dim;
        for (int column = 0; column < head_dim; ++column) {
            destination[column] = source[column];
        }
    }
}

void relative_to_absolute(const std::vector<float>& input, int length,
                          std::vector<float>& output) {
    const int relative_length = 2 * length - 1;
    const int flat_length = 2 * length * length;
    std::vector<float> flat(static_cast<size_t>(flat_length), 0.0f);
    for (int row = 0; row < length; ++row) {
        for (int column = 0; column < relative_length; ++column) {
            flat[to_index(static_cast<int64_t>(row) * 2 * length + column)] =
                input[to_index(static_cast<int64_t>(row) * relative_length +
                               column)];
        }
    }
    output.assign(static_cast<size_t>(length) * length, 0.0f);
    for (int row = 0; row < length; ++row) {
        for (int column = 0; column < length; ++column) {
            output[static_cast<size_t>(row) * length + column] =
                flat[to_index(static_cast<int64_t>(row) * relative_length +
                              (length - 1 + column))];
        }
    }
}

void absolute_to_relative(const std::vector<float>& input, int length,
                          std::vector<float>& output) {
    const int relative_length = 2 * length - 1;
    const int flat_length = 2 * length * length;
    std::vector<float> flat(static_cast<size_t>(flat_length), 0.0f);
    for (int row = 0; row < length; ++row) {
        for (int column = 0; column < length; ++column) {
            flat[to_index(static_cast<int64_t>(length) +
                          static_cast<int64_t>(row) * relative_length +
                          column)] =
                input[to_index(static_cast<int64_t>(row) * length + column)];
        }
    }
    output.assign(static_cast<size_t>(length) * relative_length, 0.0f);
    for (int row = 0; row < length; ++row) {
        for (int column = 0; column < relative_length; ++column) {
            output[static_cast<size_t>(row) * relative_length + column] =
                flat[to_index(static_cast<int64_t>(row) * 2 * length + column +
                              1)];
        }
    }
}

std::vector<float> attention_forward(const Attention& attention,
                                     const std::vector<float>& input,
                                     int length, int hidden_size, int heads,
                                     int window) {
    const int head_dim = hidden_size / heads;
    std::vector<float> query(static_cast<size_t>(length) * hidden_size);
    std::vector<float> key(static_cast<size_t>(length) * hidden_size);
    std::vector<float> value(static_cast<size_t>(length) * hidden_size);
    attention.q.forward(input.data(), length, query.data());
    attention.k.forward(input.data(), length, key.data());
    attention.v.forward(input.data(), length, value.data());

    std::vector<float> relative_key;
    std::vector<float> relative_value;
    build_relative_embedding(attention.rel_k, length, window, head_dim,
                             relative_key);
    build_relative_embedding(attention.rel_v, length, window, head_dim,
                             relative_value);

    const int relative_length = 2 * length - 1;
    const float scaling = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> concatenated(static_cast<size_t>(length) * hidden_size,
                                    0.0f);
    std::vector<float> query_head(static_cast<size_t>(length) * head_dim);
    std::vector<float> key_head(static_cast<size_t>(length) * head_dim);
    std::vector<float> value_head(static_cast<size_t>(length) * head_dim);
    std::vector<float> key_transposed(static_cast<size_t>(head_dim) * length);
    std::vector<float> relative_key_transposed(static_cast<size_t>(head_dim) *
                                               relative_length);
    std::vector<float> scores(static_cast<size_t>(length) * length);
    std::vector<float> relative_scores(static_cast<size_t>(length) *
                                       relative_length);
    std::vector<float> relative_bias(static_cast<size_t>(length) * length);
    std::vector<float> probabilities(static_cast<size_t>(length) * length);
    std::vector<float> head_output(static_cast<size_t>(length) * head_dim);
    std::vector<float> relative_weights(static_cast<size_t>(length) *
                                        relative_length);
    std::vector<float> relative_output(static_cast<size_t>(length) * head_dim);

    for (int head = 0; head < heads; ++head) {
        const int offset = head * head_dim;
        for (int row = 0; row < length; ++row) {
            for (int column = 0; column < head_dim; ++column) {
                const size_t source =
                    static_cast<size_t>(row) * hidden_size + offset + column;
                query_head[static_cast<size_t>(row) * head_dim + column] =
                    query[source] * scaling;
                key_head[static_cast<size_t>(row) * head_dim + column] =
                    key[source];
                value_head[static_cast<size_t>(row) * head_dim + column] =
                    value[source];
                key_transposed[static_cast<size_t>(column) * length + row] =
                    key[source];
            }
        }
        for (int relative = 0; relative < relative_length; ++relative) {
            for (int column = 0; column < head_dim; ++column) {
                relative_key_transposed[static_cast<size_t>(column) *
                                            relative_length +
                                        relative] =
                    relative_key[static_cast<size_t>(relative) * head_dim +
                                 column];
            }
        }

        gemm_f32(query_head.data(), key_transposed.data(), scores.data(),
                 length, length, head_dim);
        gemm_f32(query_head.data(), relative_key_transposed.data(),
                 relative_scores.data(), length, relative_length, head_dim);
        relative_to_absolute(relative_scores, length, relative_bias);
        for (size_t i = 0; i < scores.size(); ++i) {
            scores[i] += relative_bias[i];
        }
        for (int row = 0; row < length; ++row) {
            softmax(scores.data() + static_cast<int64_t>(row) * length, length,
                    probabilities.data() + static_cast<int64_t>(row) * length);
        }
        gemm_f32(probabilities.data(), value_head.data(), head_output.data(),
                 length, head_dim, length);
        absolute_to_relative(probabilities, length, relative_weights);
        gemm_f32(relative_weights.data(), relative_value.data(),
                 relative_output.data(), length, head_dim, relative_length);
        for (int row = 0; row < length; ++row) {
            for (int column = 0; column < head_dim; ++column) {
                const size_t index =
                    static_cast<size_t>(row) * hidden_size + offset + column;
                concatenated[index] =
                    head_output[static_cast<size_t>(row) * head_dim + column] +
                    relative_output[static_cast<size_t>(row) * head_dim +
                                    column];
            }
        }
    }

    std::vector<float> output(static_cast<size_t>(length) * hidden_size);
    attention.out.forward(concatenated.data(), length, output.data());
    return output;
}

// ---------------------------------------------------------------------------
// Duration flow helpers
// ---------------------------------------------------------------------------

float spline_inverse(float value, const float* unnormalized_widths,
                     const float* unnormalized_heights,
                     const float* unnormalized_derivatives, float tail_bound) {
    constexpr int kNumBins = 10;
    constexpr float kMinBinWidth = 1e-3f;
    constexpr float kMinBinHeight = 1e-3f;
    constexpr float kMinDerivative = 1e-3f;
    if (value < -tail_bound || value > tail_bound) {
        return value;
    }

    float widths[kNumBins];
    float heights[kNumBins];
    float derivatives[kNumBins + 1];
    float padded_derivatives[kNumBins + 1];
    const float constant = std::log(std::expm1(1.0f - kMinDerivative));
    padded_derivatives[0] = constant;
    padded_derivatives[kNumBins] = constant;
    for (int i = 0; i < kNumBins - 1; ++i) {
        padded_derivatives[i + 1] = unnormalized_derivatives[i];
    }
    softmax(unnormalized_widths, kNumBins, widths);
    softmax(unnormalized_heights, kNumBins, heights);
    for (int i = 0; i < kNumBins; ++i) {
        widths[i] = kMinBinWidth + (1.0f - kMinBinWidth * kNumBins) * widths[i];
        heights[i] =
            kMinBinHeight + (1.0f - kMinBinHeight * kNumBins) * heights[i];
    }
    for (int i = 0; i <= kNumBins; ++i) {
        derivatives[i] = kMinDerivative + softplus(padded_derivatives[i]);
    }

    float cumulative_widths[kNumBins + 1];
    float cumulative_heights[kNumBins + 1];
    cumulative_widths[0] = 0.0f;
    cumulative_heights[0] = 0.0f;
    for (int i = 0; i < kNumBins; ++i) {
        cumulative_widths[i + 1] = cumulative_widths[i] + widths[i];
        cumulative_heights[i + 1] = cumulative_heights[i] + heights[i];
    }
    for (int i = 0; i <= kNumBins; ++i) {
        cumulative_widths[i] =
            2.0f * tail_bound * cumulative_widths[i] - tail_bound;
        cumulative_heights[i] =
            2.0f * tail_bound * cumulative_heights[i] - tail_bound;
    }
    cumulative_widths[0] = -tail_bound;
    cumulative_widths[kNumBins] = tail_bound;
    cumulative_heights[0] = -tail_bound;
    cumulative_heights[kNumBins] = tail_bound;
    for (int i = 0; i < kNumBins; ++i) {
        widths[i] = cumulative_widths[i + 1] - cumulative_widths[i];
        heights[i] = cumulative_heights[i + 1] - cumulative_heights[i];
    }

    float bin_locations[kNumBins + 1];
    for (int i = 0; i <= kNumBins; ++i) {
        bin_locations[i] = cumulative_heights[i];
    }
    bin_locations[kNumBins] += 1e-6f;
    int bin = 0;
    for (int i = 0; i <= kNumBins; ++i) {
        if (value >= bin_locations[i]) {
            ++bin;
        }
    }
    bin -= 1;
    bin = std::max(0, std::min(kNumBins - 1, bin));

    const float input_cumwidth = cumulative_widths[bin];
    const float input_width = widths[bin];
    const float input_cumheight = cumulative_heights[bin];
    const float delta = heights[bin] / widths[bin];
    const float input_derivative = derivatives[bin];
    const float input_derivative_next = derivatives[bin + 1];
    const float input_height = heights[bin];
    const float intermediate1 =
        input_derivative + input_derivative_next - 2.0f * delta;
    const float intermediate2 = value - input_cumheight;
    const float intermediate3 = intermediate2 * intermediate1;
    const float a = input_height * (delta - input_derivative) + intermediate3;
    const float b = input_height * input_derivative - intermediate3;
    const float c = -delta * intermediate2;
    float discriminant = b * b - 4.0f * a * c;
    discriminant = std::max(discriminant, 0.0f);
    const float root = (2.0f * c) / (-b - std::sqrt(discriminant));
    return root * input_width + input_cumwidth;
}

void layer_norm_channels(const LayerNorm& norm, const float* x, int channels,
                         int length, float* y) {
    for (int position = 0; position < length; ++position) {
        double mean = 0.0;
        for (int channel = 0; channel < channels; ++channel) {
            mean += static_cast<double>(
                x[static_cast<int64_t>(channel) * length + position]);
        }
        mean /= static_cast<double>(channels);
        double variance = 0.0;
        for (int channel = 0; channel < channels; ++channel) {
            const double delta =
                static_cast<double>(
                    x[static_cast<int64_t>(channel) * length + position]) -
                mean;
            variance += delta * delta;
        }
        variance /= static_cast<double>(channels);
        const float inverse_std =
            1.0f / std::sqrt(static_cast<float>(variance) + kLayerNormEps);
        for (int channel = 0; channel < channels; ++channel) {
            const int64_t index =
                static_cast<int64_t>(channel) * length + position;
            y[index] = (x[index] - static_cast<float>(mean)) * inverse_std *
                           norm.weight.data()[channel] +
                       norm.bias.data()[channel];
        }
    }
}

void dds_forward(const Dds& dds, const std::vector<float>& input,
                 const std::vector<float>* conditioning, int channels,
                 int length, std::vector<float>& output,
                 std::vector<float>& scratch) {
    output = input;
    if (conditioning != nullptr) {
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] += (*conditioning)[i];
        }
    }
    std::vector<float> hidden(static_cast<size_t>(channels) * length);
    std::vector<float> temporary(static_cast<size_t>(channels) * length);
    for (int layer = 0; layer < kDdsLayers; ++layer) {
        dds.dilated[layer].forward(output.data(), length, hidden.data(),
                                   scratch);
        layer_norm_channels(dds.norm1[layer], hidden.data(), channels, length,
                            temporary.data());
        for (float& value : temporary) {
            value = gelu(value);
        }
        dds.pointwise[layer].forward(temporary.data(), length, hidden.data(),
                                     scratch);
        layer_norm_channels(dds.norm2[layer], hidden.data(), channels, length,
                            temporary.data());
        for (size_t i = 0; i < output.size(); ++i) {
            output[i] += gelu(temporary[i]);
        }
    }
}

void conv_flow_reverse(const ConvFlow& flow, std::vector<float>& latents,
                       const std::vector<float>& conditioning, int channels,
                       int length, std::vector<float>& scratch) {
    std::vector<float> first(static_cast<size_t>(length));
    std::vector<float> second(static_cast<size_t>(length));
    for (int i = 0; i < length; ++i) {
        first[static_cast<size_t>(i)] = latents[static_cast<size_t>(i)];
        second[static_cast<size_t>(i)] =
            latents[to_index(static_cast<int64_t>(length) + i)];
    }
    std::vector<float> hidden(static_cast<size_t>(channels) * length, 0.0f);
    flow.conv_pre.forward(first.data(), length, hidden.data(), scratch);
    std::vector<float> dds_output;
    dds_forward(flow.dds, hidden, &conditioning, channels, length, dds_output,
                scratch);
    std::vector<float> projection;
    projection.assign(static_cast<size_t>(29) * length, 0.0f);
    flow.conv_proj.forward(dds_output.data(), length, projection.data(),
                           scratch);
    const float scale = 1.0f / std::sqrt(static_cast<float>(channels));
    std::array<float, 10> widths{};
    std::array<float, 10> heights{};
    std::array<float, 9> derivatives{};
    for (int position = 0; position < length; ++position) {
        for (int i = 0; i < 10; ++i) {
            widths[static_cast<size_t>(i)] =
                projection[static_cast<size_t>(i) * length + position] * scale;
            heights[static_cast<size_t>(i)] =
                projection[static_cast<size_t>(10 + i) * length + position] *
                scale;
        }
        for (int i = 0; i < 9; ++i) {
            derivatives[static_cast<size_t>(i)] =
                projection[static_cast<size_t>(20 + i) * length + position];
        }
        second[static_cast<size_t>(position)] =
            spline_inverse(second[static_cast<size_t>(position)], widths.data(),
                           heights.data(), derivatives.data(), 5.0f);
    }
    for (int i = 0; i < length; ++i) {
        latents[static_cast<size_t>(i)] = first[static_cast<size_t>(i)];
        latents[to_index(static_cast<int64_t>(length) + i)] =
            second[static_cast<size_t>(i)];
    }
}

void affine_reverse(const ElementwiseAffine& affine, std::vector<float>& x,
                    int length) {
    for (int channel = 0; channel < 2; ++channel) {
        const float scale = std::exp(-affine.log_scale[channel]);
        float* values = x.data() + static_cast<int64_t>(channel) * length;
        for (int i = 0; i < length; ++i) {
            values[i] = (values[i] - affine.translate[channel]) * scale;
        }
    }
}

void duration_predictor(const DurationPredictor& predictor,
                        const std::vector<float>& hidden, int channels,
                        int length, float speed, float noise_scale,
                        std::mt19937_64& rng, std::vector<int>& durations) {
    std::vector<float> scratch;
    std::vector<float> pre;
    pre.assign(static_cast<size_t>(channels) * length, 0.0f);
    predictor.conv_pre.forward(hidden.data(), length, pre.data(), scratch);
    std::vector<float> dds_output;
    dds_forward(predictor.dds, pre, nullptr, channels, length, dds_output,
                scratch);
    std::vector<float> conditioning;
    conditioning.assign(static_cast<size_t>(channels) * length, 0.0f);
    predictor.conv_proj.forward(dds_output.data(), length, conditioning.data(),
                                scratch);

    std::vector<float> latents(static_cast<size_t>(2 * length), 0.0f);
    if (noise_scale > 0.0f) {
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (float& value : latents) {
            value = normal(rng) * noise_scale;
        }
    }

    reverse_channels(latents, 2, length);
    conv_flow_reverse(predictor.flows[3], latents, conditioning, channels,
                      length, scratch);
    reverse_channels(latents, 2, length);
    conv_flow_reverse(predictor.flows[2], latents, conditioning, channels,
                      length, scratch);
    reverse_channels(latents, 2, length);
    conv_flow_reverse(predictor.flows[1], latents, conditioning, channels,
                      length, scratch);
    reverse_channels(latents, 2, length);
    affine_reverse(predictor.affine, latents, length);

    durations.assign(static_cast<size_t>(length), 0);
    const float inverse_speed = 1.0f / speed;
    for (int i = 0; i < length; ++i) {
        const float value =
            std::exp(latents[static_cast<size_t>(i)]) * inverse_speed;
        durations[static_cast<size_t>(i)] =
            static_cast<int>(std::ceil(std::max(0.0f, value)));
    }
}

int64_t duration_sum(const std::vector<int>& durations) {
    int64_t sum = 0;
    for (int value : durations) {
        sum += value;
    }
    return sum;
}

void repeat_prior(const std::vector<float>& prior_means,
                  const std::vector<float>& prior_log_variances,
                  const std::vector<int>& durations, int flow_size,
                  std::vector<float>& means, std::vector<float>& log_variances,
                  int64_t& frames) {
    const int64_t total = duration_sum(durations);
    frames = std::max<int64_t>(total, 1);
    means.assign(static_cast<size_t>(frames) * flow_size, 0.0f);
    log_variances.assign(static_cast<size_t>(frames) * flow_size, 0.0f);
    if (total == 0) {
        return;
    }
    int64_t frame = 0;
    for (size_t token = 0; token < durations.size(); ++token) {
        for (int repeat = 0; repeat < durations[token]; ++repeat) {
            for (int channel = 0; channel < flow_size; ++channel) {
                const size_t target =
                    static_cast<size_t>(channel) * static_cast<size_t>(frames) +
                    static_cast<size_t>(frame);
                means[target] = prior_means[token * flow_size + channel];
                log_variances[target] =
                    prior_log_variances[token * flow_size + channel];
            }
            ++frame;
        }
    }
}

// ---------------------------------------------------------------------------
// Prior flow and decoder
// ---------------------------------------------------------------------------

void wavenet_forward(const WaveNet& wavenet, const std::vector<float>& input,
                     int channels, int length, std::vector<float>& output,
                     std::vector<float>& scratch) {
    std::vector<float> current = input;
    output.assign(input.size(), 0.0f);
    const int double_channels = 2 * channels;
    std::vector<float> hidden;
    hidden.assign(static_cast<size_t>(double_channels) * length, 0.0f);
    std::vector<float> acts(static_cast<size_t>(channels) * length);
    std::vector<float> residual_skip;
    for (int layer = 0; layer < kWaveNetLayers; ++layer) {
        wavenet.in_layers[layer].forward(current.data(), length, hidden.data(),
                                         scratch);
        for (int channel = 0; channel < channels; ++channel) {
            for (int position = 0; position < length; ++position) {
                const float tangent = std::tanh(
                    hidden[static_cast<size_t>(channel) * length + position]);
                const float gate = sigmoidf(
                    hidden[static_cast<size_t>(channels + channel) * length +
                           position]);
                acts[static_cast<size_t>(channel) * length + position] =
                    tangent * gate;
            }
        }
        residual_skip.assign(static_cast<size_t>(double_channels) * length,
                             0.0f);
        wavenet.res_skip_layers[layer].forward(acts.data(), length,
                                               residual_skip.data(), scratch);
        if (layer + 1 < kWaveNetLayers) {
            for (int channel = 0; channel < channels; ++channel) {
                for (int position = 0; position < length; ++position) {
                    current[static_cast<size_t>(channel) * length + position] +=
                        residual_skip[static_cast<size_t>(channel) * length +
                                      position];
                    output[static_cast<size_t>(channel) * length + position] +=
                        residual_skip[static_cast<size_t>(channels + channel) *
                                          length +
                                      position];
                }
            }
        } else {
            for (size_t i = 0; i < output.size(); ++i) {
                output[i] += residual_skip[i];
            }
        }
    }
}

void coupling_reverse(const CouplingLayer& layer, std::vector<float>& x,
                      int flow_size, int length, std::vector<float>& scratch) {
    const int half = flow_size / 2;
    std::vector<float> first(static_cast<size_t>(half) * length);
    std::vector<float> second(static_cast<size_t>(half) * length);
    for (int channel = 0; channel < half; ++channel) {
        for (int position = 0; position < length; ++position) {
            first[static_cast<size_t>(channel) * length + position] =
                x[static_cast<size_t>(channel) * length + position];
            second[static_cast<size_t>(channel) * length + position] =
                x[static_cast<size_t>(half + channel) * length + position];
        }
    }
    std::vector<float> hidden;
    hidden.assign(static_cast<size_t>(flow_size) * length, 0.0f);
    layer.conv_pre.forward(first.data(), length, hidden.data(), scratch);
    std::vector<float> wavenet_output;
    wavenet_forward(layer.wavenet, hidden, flow_size, length, wavenet_output,
                    scratch);
    std::vector<float> mean;
    mean.assign(static_cast<size_t>(half) * length, 0.0f);
    layer.conv_post.forward(wavenet_output.data(), length, mean.data(),
                            scratch);
    for (int channel = 0; channel < half; ++channel) {
        for (int position = 0; position < length; ++position) {
            const int64_t index =
                static_cast<int64_t>(channel) * length + position;
            x[static_cast<size_t>(channel) * length + position] = first[index];
            x[static_cast<size_t>(half + channel) * length + position] =
                second[index] - mean[static_cast<size_t>(index)];
        }
    }
}

std::vector<float> flow_reverse(const std::vector<CouplingLayer>& flows,
                                const std::vector<float>& input, int flow_size,
                                int length) {
    std::vector<float> x = input;
    std::vector<float> scratch;
    for (int index = kPriorFlows - 1; index >= 0; --index) {
        reverse_channels(x, flow_size, length);
        coupling_reverse(flows[static_cast<size_t>(index)], x, flow_size,
                         length, scratch);
    }
    return x;
}

std::vector<float> resblock_forward(const HiFiResBlock& block,
                                    const std::vector<float>& input,
                                    int channels, int length,
                                    std::vector<float>& scratch) {
    std::vector<float> x = input;
    std::vector<float> hidden;
    std::vector<float> first_output;
    std::vector<float> second_output;
    for (int branch = 0; branch < 3; ++branch) {
        std::vector<float> residual;
        const int out1 = block.convs1[branch].output_length(length);
        const int out2 = block.convs2[branch].output_length(length);
        require(out1 == length && out2 == length,
                "resblock convolution changes the sequence length: length=" +
                    std::to_string(length) + " out1=" + std::to_string(out1) +
                    " out2=" + std::to_string(out2) + " kernel=" +
                    std::to_string(block.convs1[branch].kernel) + " dilation=" +
                    std::to_string(block.convs1[branch].dilation) +
                    " padding=" + std::to_string(block.convs1[branch].padding));
        residual = x;
        hidden = x;
        for (float& value : hidden) {
            value = leaky_relu(value);
        }
        first_output.assign(static_cast<size_t>(channels) * length, 0.0f);
        block.convs1[branch].forward(hidden.data(), length, first_output.data(),
                                     scratch);
        for (float& value : first_output) {
            value = leaky_relu(value);
        }
        second_output.assign(static_cast<size_t>(channels) * length, 0.0f);
        block.convs2[branch].forward(first_output.data(), length,
                                     second_output.data(), scratch);
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = second_output[i] + residual[i];
        }
    }
    return x;
}

std::vector<float> decoder_forward(const Decoder& decoder,
                                   const std::vector<float>& spectrogram,
                                   int frames, bool profile) {
    std::vector<float> scratch;
    auto last = std::chrono::steady_clock::now();
    const auto mark = [&](const std::string& label) {
        if (!profile) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        std::fprintf(
            stderr, "tts: %s %.1f ms\n", label.c_str(),
            std::chrono::duration<double, std::milli>(now - last).count());
        last = now;
    };
    int channels = 512;
    std::vector<float> current;
    current.assign(static_cast<size_t>(channels) * frames, 0.0f);
    decoder.conv_pre.forward(spectrogram.data(), frames, current.data(),
                             scratch);
    mark("decoder pre");
    int length = frames;
    for (int stage = 0; stage < 4; ++stage) {
        for (float& value : current) {
            value = leaky_relu(value);
        }
        const int output_length =
            decoder.upsampler[stage].output_length(length);
        std::vector<float> upsampled(
            static_cast<size_t>(decoder.upsampler[stage].out_channels) *
            output_length);
        decoder.upsampler[stage].forward(current.data(), length,
                                         upsampled.data());
        current = std::move(upsampled);
        length = output_length;
        channels = decoder.upsampler[stage].out_channels;
        mark("decoder stage " + std::to_string(stage) + " upsample");
        std::vector<float> summed(static_cast<size_t>(channels) * length, 0.0f);
        for (int branch = 0; branch < 3; ++branch) {
            std::vector<float> block_output =
                resblock_forward(decoder.resblocks[stage * 3 + branch], current,
                                 channels, length, scratch);
            for (size_t i = 0; i < summed.size(); ++i) {
                summed[i] += block_output[i];
            }
        }
        const float inverse = 1.0f / 3.0f;
        for (size_t i = 0; i < summed.size(); ++i) {
            current[i] = summed[i] * inverse;
        }
        mark("decoder stage " + std::to_string(stage) + " resblocks");
    }
    for (float& value : current) {
        value = leaky_relu(value, 0.01f);
    }
    std::vector<float> waveform(
        static_cast<size_t>(decoder.conv_post.out_channels) * length);
    decoder.conv_post.forward(current.data(), length, waveform.data(), scratch);
    for (float& value : waveform) {
        value = std::tanh(value);
    }
    mark("decoder post");
    return waveform;
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

}  // namespace

struct Model::Impl {
    Config config;
    std::map<std::string, int> vocab;
    std::unique_ptr<SafetensorsFile> safetensors;
    std::unique_ptr<WeightFile> audw;

    Tensor embed;
    std::vector<EncoderLayer> layers;
    Linear project;
    DurationPredictor duration;
    std::vector<CouplingLayer> flow;
    Decoder decoder;

    std::vector<float>
    encode_text(const std::vector<int>& ids, std::vector<float>& prior_means,
                std::vector<float>& prior_log_variances) const;

    Tensor tensor(const std::string& name) const {
        if (audw) {
            return audw->f32(name);
        }
        const SafetensorInfo* info = safetensors->find(name);
        require(info != nullptr, "missing weight tensor: " + name);
        // Safetensors payload is a raw byte view; this cast is intentional.
        // cppcheck-suppress invalidPointerCast
        return Tensor::view(
            info->shape,
            const_cast<float*>(reinterpret_cast<const float*>(
                safetensors->mapping()->data() + info->absolute_offset)),
            safetensors->mapping());
    }

    bool has(const std::string& name) const {
        return audw ? audw->contains(name) : safetensors->contains(name);
    }

    void load_linear(const std::string& prefix, Linear& linear,
                     bool allow_rank3 = false) const {
        Tensor weight = tensor(prefix + ".weight");
        require(weight.rank() == 2 ||
                    (allow_rank3 && weight.rank() == 3 && weight.size(2) == 1),
                "linear weight must be rank 2: " + prefix);
        const int out_features = static_cast<int>(weight.size(0));
        const int in_features = static_cast<int>(weight.size(1));
        linear.in = in_features;
        linear.out = out_features;
        linear.weight.resize(static_cast<size_t>(in_features) * out_features);
        for (int out = 0; out < out_features; ++out) {
            for (int in = 0; in < in_features; ++in) {
                linear.weight[static_cast<size_t>(in) * out_features + out] =
                    weight.data()[static_cast<int64_t>(out) * in_features + in];
            }
        }
        Tensor bias = tensor(prefix + ".bias");
        require_shape(bias, {out_features}, prefix + ".bias");
        linear.bias.assign(bias.data(), bias.data() + out_features);
    }

    void load_conv(const std::string& prefix, Conv1d& conv, int stride,
                   int padding, int dilation, int groups) const {
        conv.weight = tensor(prefix + ".weight");
        conv.stride = stride;
        conv.padding = padding;
        conv.dilation = dilation;
        conv.groups = groups;
        require(conv.weight.rank() == 3,
                "conv weight must be rank 3: " + prefix);
        conv.out_channels = static_cast<int>(conv.weight.size(0));
        conv.kernel = static_cast<int>(conv.weight.size(2));
        conv.in_channels = static_cast<int>(conv.weight.size(1)) * groups;
        if (has(prefix + ".bias")) {
            conv.bias = tensor(prefix + ".bias");
            require_shape(conv.bias, {conv.out_channels}, prefix + ".bias");
            conv.has_bias = true;
        } else {
            conv.has_bias = false;
        }
    }

    void load_conv_transpose(const std::string& prefix, ConvTranspose1d& conv,
                             int stride, int padding) const {
        conv.weight = tensor(prefix + ".weight");
        require(conv.weight.rank() == 3,
                "transposed conv weight must be rank 3: " + prefix);
        conv.in_channels = static_cast<int>(conv.weight.size(0));
        conv.out_channels = static_cast<int>(conv.weight.size(1));
        conv.kernel = static_cast<int>(conv.weight.size(2));
        conv.stride = stride;
        conv.padding = padding;
        conv.bias = tensor(prefix + ".bias");
        require_shape(conv.bias, {conv.out_channels}, prefix + ".bias");
        conv.transposed_weight.resize(static_cast<size_t>(conv.in_channels) *
                                      conv.out_channels * conv.kernel);
        for (int in = 0; in < conv.in_channels; ++in) {
            for (int out = 0; out < conv.out_channels; ++out) {
                for (int tap = 0; tap < conv.kernel; ++tap) {
                    conv.transposed_weight[to_index(
                        (static_cast<int64_t>(tap) * conv.out_channels + out) *
                            conv.in_channels +
                        in)] =
                        conv.weight.data()[to_index((static_cast<int64_t>(in) *
                                                         conv.out_channels +
                                                     out) *
                                                    conv.kernel) +
                                           tap];
                }
            }
        }
    }

    void load_norm(const std::string& prefix, LayerNorm& norm, int size) const {
        norm.size = size;
        norm.weight = tensor(prefix + ".weight");
        norm.bias = tensor(prefix + ".bias");
        require_shape(norm.weight, {size}, prefix + ".weight");
        require_shape(norm.bias, {size}, prefix + ".bias");
    }

    void load_wavenet(const std::string& prefix, WaveNet& wavenet,
                      int channels) const {
        for (int layer = 0; layer < kWaveNetLayers; ++layer) {
            const std::string base =
                prefix + ".in_layers." + std::to_string(layer);
            load_conv(base, wavenet.in_layers[layer], 1, (5 - 1) / 2, 1, 1);
            require(wavenet.in_layers[layer].out_channels == 2 * channels,
                    "unexpected wavenet input channels: " + base);
        }
        for (int layer = 0; layer < kWaveNetLayers; ++layer) {
            const std::string base =
                prefix + ".res_skip_layers." + std::to_string(layer);
            load_conv(base, wavenet.res_skip_layers[layer], 1, 0, 1, 1);
            const int expected =
                layer + 1 == kWaveNetLayers ? channels : 2 * channels;
            require(wavenet.res_skip_layers[layer].out_channels == expected,
                    "unexpected wavenet skip channels: " + base);
        }
    }

    void load_coupling(const std::string& prefix, CouplingLayer& coupling,
                       int flow_size) const {
        load_conv(prefix + ".conv_pre", coupling.conv_pre, 1, 0, 1, 1);
        require(coupling.conv_pre.in_channels == flow_size / 2 &&
                    coupling.conv_pre.out_channels == flow_size,
                "unexpected coupling conv_pre: " + prefix);
        load_conv(prefix + ".conv_post", coupling.conv_post, 1, 0, 1, 1);
        require(coupling.conv_post.in_channels == flow_size &&
                    coupling.conv_post.out_channels == flow_size / 2,
                "unexpected coupling conv_post: " + prefix);
        load_wavenet(prefix + ".wavenet", coupling.wavenet, flow_size);
    }

    void load_dds(const std::string& prefix, Dds& dds, int channels) const {
        for (int layer = 0; layer < kDdsLayers; ++layer) {
            int dilation = 1;
            for (int i = 1; i <= layer; ++i) {
                dilation *= 3;
            }
            const std::string base =
                prefix + ".convs_dilated." + std::to_string(layer);
            load_conv(base, dds.dilated[layer], 1, dilation, dilation,
                      channels);
            require(dds.dilated[layer].out_channels == channels &&
                        dds.dilated[layer].kernel == 3,
                    "unexpected dilated conv: " + base);
            const std::string pointwise =
                prefix + ".convs_pointwise." + std::to_string(layer);
            load_conv(pointwise, dds.pointwise[layer], 1, 0, 1, 1);
            const std::string norm1 =
                prefix + ".norms_1." + std::to_string(layer);
            load_norm(norm1, dds.norm1[layer], channels);
            const std::string norm2 =
                prefix + ".norms_2." + std::to_string(layer);
            load_norm(norm2, dds.norm2[layer], channels);
        }
    }

    void load_conv_flow(const std::string& prefix, ConvFlow& conv_flow,
                        int channels) const {
        load_conv(prefix + ".conv_pre", conv_flow.conv_pre, 1, 0, 1, 1);
        require(conv_flow.conv_pre.in_channels == 1 &&
                    conv_flow.conv_pre.out_channels == channels,
                "unexpected duration conv_pre: " + prefix);
        load_dds(prefix + ".conv_dds", conv_flow.dds, channels);
        load_conv(prefix + ".conv_proj", conv_flow.conv_proj, 1, 0, 1, 1);
        require(conv_flow.conv_proj.in_channels == channels &&
                    conv_flow.conv_proj.out_channels == 29,
                "unexpected duration conv_proj: " + prefix);
    }

    void load_weights() {
        const int hidden = config.hidden_size;
        const int flow_size = config.flow_size;
        embed = tensor("text_encoder.embed_tokens.weight");
        require(embed.rank() == 2 && embed.size(1) == hidden,
                "unexpected token embedding shape");
        config.vocab_size = static_cast<int>(embed.size(0));

        layers.resize(static_cast<size_t>(config.num_hidden_layers));
        for (int layer = 0; layer < config.num_hidden_layers; ++layer) {
            EncoderLayer& target = layers[static_cast<size_t>(layer)];
            const std::string base =
                "text_encoder.encoder.layers." + std::to_string(layer);
            load_linear(base + ".attention.q_proj", target.attention.q);
            load_linear(base + ".attention.k_proj", target.attention.k);
            load_linear(base + ".attention.v_proj", target.attention.v);
            load_linear(base + ".attention.out_proj", target.attention.out);
            target.attention.rel_k = tensor(base + ".attention.emb_rel_k");
            target.attention.rel_v = tensor(base + ".attention.emb_rel_v");
            const int head_dim = hidden / config.num_attention_heads;
            require_shape(target.attention.rel_k,
                          {1, 2 * config.window_size + 1, head_dim},
                          base + ".attention.emb_rel_k");
            require_shape(target.attention.rel_v,
                          {1, 2 * config.window_size + 1, head_dim},
                          base + ".attention.emb_rel_v");
            load_norm(base + ".layer_norm", target.layer_norm, hidden);
            load_conv(base + ".feed_forward.conv_1", target.ff1, 1, 1, 1, 1);
            load_conv(base + ".feed_forward.conv_2", target.ff2, 1, 1, 1, 1);
            require(target.ff1.in_channels == hidden &&
                        target.ff1.out_channels == config.ffn_dim,
                    "unexpected feed-forward conv_1 shape");
            require(target.ff2.in_channels == config.ffn_dim &&
                        target.ff2.out_channels == hidden,
                    "unexpected feed-forward conv_2 shape");
            load_norm(base + ".final_layer_norm", target.final_layer_norm,
                      hidden);
        }

        load_linear("text_encoder.project", project, true);
        require(project.in == hidden && project.out == 2 * flow_size,
                "unexpected text projection shape");

        load_conv("duration_predictor.conv_pre", duration.conv_pre, 1, 0, 1, 1);
        require(duration.conv_pre.in_channels == hidden &&
                    duration.conv_pre.out_channels == hidden,
                "unexpected duration conv_pre shape");
        load_dds("duration_predictor.conv_dds", duration.dds, hidden);
        load_conv("duration_predictor.conv_proj", duration.conv_proj, 1, 0, 1,
                  1);
        require(duration.conv_proj.in_channels == hidden &&
                    duration.conv_proj.out_channels == hidden,
                "unexpected duration conv_proj shape");
        const Tensor translate = tensor("duration_predictor.flows.0.translate");
        const Tensor log_scale = tensor("duration_predictor.flows.0.log_scale");
        require_shape(translate, {2, 1},
                      "duration_predictor.flows.0.translate");
        require_shape(log_scale, {2, 1},
                      "duration_predictor.flows.0.log_scale");
        duration.affine.translate[0] = translate.data()[0];
        duration.affine.translate[1] = translate.data()[1];
        duration.affine.log_scale[0] = log_scale.data()[0];
        duration.affine.log_scale[1] = log_scale.data()[1];
        for (int index = 0; index < 4; ++index) {
            load_conv_flow("duration_predictor.flows." +
                               std::to_string(index + 1),
                           duration.flows[index], hidden);
        }

        flow.resize(kPriorFlows);
        for (int index = 0; index < kPriorFlows; ++index) {
            load_coupling("flow.flows." + std::to_string(index),
                          flow[static_cast<size_t>(index)], flow_size);
        }

        load_conv("decoder.conv_pre", decoder.conv_pre, 1, 3, 1, 1);
        require(decoder.conv_pre.in_channels == flow_size &&
                    decoder.conv_pre.out_channels == 512,
                "unexpected decoder conv_pre shape");
        for (int stage = 0; stage < 4; ++stage) {
            load_conv_transpose(
                "decoder.upsampler." + std::to_string(stage),
                decoder.upsampler[stage], kUpsampleRates[stage],
                (kUpsampleKernels[stage] - kUpsampleRates[stage]) / 2);
            require(decoder.upsampler[stage].kernel == kUpsampleKernels[stage],
                    "unexpected upsampler kernel size");
        }
        for (int block = 0; block < 12; ++block) {
            HiFiResBlock& target = decoder.resblocks[block];
            const int stage = block / 3;
            const int kernel = kResblockKernels[block % 3];
            const int channels = 512 >> (stage + 1);
            const std::string base =
                "decoder.resblocks." + std::to_string(block);
            for (int j = 0; j < 3; ++j) {
                const int dilation = kResblockDilations[j];
                const int padding1 = (kernel * dilation - dilation) / 2;
                const int padding2 = (kernel - 1) / 2;
                load_conv(base + ".convs1." + std::to_string(j),
                          target.convs1[j], 1, padding1, dilation, 1);
                load_conv(base + ".convs2." + std::to_string(j),
                          target.convs2[j], 1, padding2, 1, 1);
                require(target.convs1[j].in_channels == channels &&
                            target.convs1[j].out_channels == channels &&
                            target.convs1[j].kernel == kernel,
                        "unexpected resblock convs1 shape");
                require(target.convs2[j].in_channels == channels &&
                            target.convs2[j].out_channels == channels &&
                            target.convs2[j].kernel == kernel,
                        "unexpected resblock convs2 shape");
            }
        }
        load_conv("decoder.conv_post", decoder.conv_post, 1, 3, 1, 1);
        require(decoder.conv_post.in_channels == 32 &&
                    decoder.conv_post.out_channels == 1,
                "unexpected decoder conv_post shape");
    }
};

// ---------------------------------------------------------------------------
// Text encoder
// ---------------------------------------------------------------------------

std::vector<float>
Model::Impl::encode_text(const std::vector<int>& ids,
                         std::vector<float>& prior_means,
                         std::vector<float>& prior_log_variances) const {
    const Impl& impl = *this;
    const int length = static_cast<int>(ids.size());
    const int hidden = impl.config.hidden_size;
    const float embedding_scale = std::sqrt(static_cast<float>(hidden));
    std::vector<float> x(static_cast<size_t>(length) * hidden);
    for (int position = 0; position < length; ++position) {
        const int token = ids[static_cast<size_t>(position)];
        require(token >= 0 && token < impl.config.vocab_size,
                "token id out of range");
        const float* source =
            impl.embed.data() + static_cast<int64_t>(token) * hidden;
        float* destination = x.data() + static_cast<int64_t>(position) * hidden;
        for (int channel = 0; channel < hidden; ++channel) {
            destination[channel] = source[channel] * embedding_scale;
        }
    }

    std::vector<float> normalized(static_cast<size_t>(length) * hidden);
    std::vector<float> feed_forward;
    std::vector<float> channel_major;
    std::vector<float> channel_output;
    std::vector<float> scratch;
    for (int layer = 0; layer < impl.config.num_hidden_layers; ++layer) {
        const EncoderLayer& current = impl.layers[static_cast<size_t>(layer)];
        const std::vector<float> attention = attention_forward(
            current.attention, x, length, hidden,
            impl.config.num_attention_heads, impl.config.window_size);
        for (size_t i = 0; i < x.size(); ++i) {
            normalized[i] = x[i] + attention[i];
        }
        current.layer_norm.forward_rows(normalized.data(), length, x.data());

        transpose_to_channel_major(x, length, hidden, channel_major);
        channel_output.assign(static_cast<size_t>(impl.config.ffn_dim) * length,
                              0.0f);
        current.ff1.forward(channel_major.data(), length, channel_output.data(),
                            scratch);
        for (float& value : channel_output) {
            value = value > 0.0f ? value : 0.0f;
        }
        std::vector<float> second_output(static_cast<size_t>(hidden) * length,
                                         0.0f);
        current.ff2.forward(channel_output.data(), length, second_output.data(),
                            scratch);
        transpose_to_channel_major(second_output, hidden, length, feed_forward);
        for (size_t i = 0; i < x.size(); ++i) {
            normalized[i] = x[i] + feed_forward[i];
        }
        current.final_layer_norm.forward_rows(normalized.data(), length,
                                              x.data());
    }

    std::vector<float> projected(static_cast<size_t>(length) * 2 *
                                 impl.config.flow_size);
    impl.project.forward(x.data(), length, projected.data());
    prior_means.assign(static_cast<size_t>(length) * impl.config.flow_size,
                       0.0f);
    prior_log_variances.assign(
        static_cast<size_t>(length) * impl.config.flow_size, 0.0f);
    for (int position = 0; position < length; ++position) {
        for (int channel = 0; channel < impl.config.flow_size; ++channel) {
            const int64_t source =
                static_cast<int64_t>(position) * 2 * impl.config.flow_size +
                channel;
            prior_means[static_cast<size_t>(position) * impl.config.flow_size +
                        channel] = projected[static_cast<size_t>(source)];
            prior_log_variances[static_cast<size_t>(position) *
                                    impl.config.flow_size +
                                channel] =
                projected[static_cast<size_t>(source + impl.config.flow_size)];
        }
    }
    return x;
}

namespace {

int read_int(const Json& root, const char* key, int fallback) {
    const Json* value = root.find(key);
    return value == nullptr ? fallback
                            : static_cast<int>(value->as_int(fallback));
}

float read_float(const Json& root, const char* key, float fallback) {
    const Json* value = root.find(key);
    return value == nullptr ? fallback : static_cast<float>(value->number);
}

bool read_bool(const Json& root, const char* key, bool fallback) {
    const Json* value = root.find(key);
    return value == nullptr ? fallback : value->as_bool(fallback);
}

Config load_config(const std::filesystem::path& model_dir) {
    const Json root = Json::parse_file((model_dir / "config.json").string());
    const Json tokenizer =
        Json::parse_file((model_dir / "tokenizer_config.json").string());
    Config config;
    config.sample_rate = read_int(root, "sampling_rate", 16000);
    config.hidden_size = read_int(root, "hidden_size", 192);
    config.ffn_dim = read_int(root, "ffn_dim", 768);
    config.num_attention_heads = read_int(root, "num_attention_heads", 2);
    config.num_hidden_layers = read_int(root, "num_hidden_layers", 6);
    config.flow_size = read_int(root, "flow_size", 192);
    config.window_size = read_int(root, "window_size", 4);
    config.vocab_size = read_int(root, "vocab_size", 0);
    config.speaking_rate = read_float(root, "speaking_rate", 1.0f);
    config.noise_scale = read_float(root, "noise_scale", 0.0f);
    config.noise_scale_duration =
        read_float(root, "noise_scale_duration", 0.0f);
    config.add_blank = read_bool(tokenizer, "add_blank", true);
    config.normalize = read_bool(tokenizer, "normalize", true);
    config.phonemize = read_bool(tokenizer, "phonemize", false);
    config.is_uroman = read_bool(tokenizer, "is_uroman", false);
    require(config.sample_rate > 0, "invalid TTS sample rate");
    require(config.hidden_size > 0 && config.ffn_dim > 0,
            "invalid TTS hidden size");
    require(config.num_attention_heads > 0 &&
                config.hidden_size % config.num_attention_heads == 0,
            "invalid TTS attention head count");
    require(config.flow_size > 0 && config.flow_size % 2 == 0,
            "invalid TTS flow size");
    require(!config.phonemize,
            "this runtime supports character-level MMS-TTS checkpoints only");
    require(!config.is_uroman, "uroman tokenization is not supported");
    return config;
}

std::map<std::string, int> load_vocab(const std::filesystem::path& path) {
    const Json root = Json::parse_file(path.string());
    require(root.is_object(), "vocab.json must contain a JSON object");
    std::map<std::string, int> vocab;
    for (const auto& entry : root.object) {
        require(entry.second.is_number(), "vocab.json values must be numbers");
        vocab[entry.first] = static_cast<int>(entry.second.as_int());
    }
    require(!vocab.empty(), "vocab.json is empty");
    return vocab;
}

}  // namespace

Model::Model() = default;
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

Model Model::load(const std::filesystem::path& model_dir, bool verbose) {
    require(std::filesystem::exists(model_dir / "config.json"),
            "missing config.json in " + model_dir.string());
    require(std::filesystem::exists(model_dir / "vocab.json"),
            "missing vocab.json in " + model_dir.string());
    require(std::filesystem::exists(model_dir / "tokenizer_config.json"),
            "missing tokenizer_config.json in " + model_dir.string());

    auto impl = std::make_unique<Impl>();
    impl->config = load_config(model_dir);
    impl->vocab = load_vocab(model_dir / "vocab.json");

    const auto safetensors_path = model_dir / "model.safetensors";
    const auto audw_path = model_dir / "model.audw";
    int64_t parameters = 0;
    if (std::filesystem::exists(audw_path)) {
        impl->audw = std::make_unique<WeightFile>(WeightFile::load(audw_path));
        impl->config.weights = "model.audw";
        for (const WeightInfo& info : impl->audw->tensors()) {
            parameters += shape_numel(info.shape);
        }
    } else if (std::filesystem::exists(safetensors_path)) {
        impl->safetensors = std::make_unique<SafetensorsFile>(
            SafetensorsFile::load(safetensors_path));
        impl->config.weights = "model.safetensors";
        for (const SafetensorInfo& info : impl->safetensors->tensors()) {
            parameters += shape_numel(info.shape);
        }
    } else {
        throw std::runtime_error(
            "missing model.audw or model.safetensors in " + model_dir.string() +
            " (run tools/export_mms_tts.py to export the checkpoint)");
    }
    impl->config.parameters = parameters;
    impl->load_weights();
    require(impl->config.vocab_size == static_cast<int>(impl->embed.size(0)) &&
                static_cast<int>(impl->vocab.size()) == impl->config.vocab_size,
            "vocab.json size does not match the token embedding");

    if (verbose) {
        std::fprintf(stderr,
                     "tts: loaded %s (%lld parameters, %d layers, %d vocab)\n",
                     impl->config.weights.c_str(),
                     static_cast<long long>(impl->config.parameters),
                     impl->config.num_hidden_layers, impl->config.vocab_size);
    }

    Model model;
    model.impl_ = std::move(impl);
    return model;
}

const Config& Model::config() const {
    return impl_->config;
}

std::vector<int> Model::tokenize(const std::string& text) const {
    const Config& config = impl_->config;
    std::string filtered;
    for (const std::string& raw : split_utf8(text)) {
        const std::string character =
            config.normalize ? lowercase_ascii(raw) : raw;
        if (impl_->vocab.find(character) != impl_->vocab.end()) {
            filtered += character;
        }
    }
    trim_spaces(filtered);
    require(!filtered.empty(), "text is empty after tokenization");

    const std::vector<std::string> characters = split_utf8(filtered);
    std::vector<int> ids;
    ids.reserve(characters.size() * 2 + 1);
    if (config.add_blank) {
        ids.push_back(0);
    }
    for (const std::string& character : characters) {
        const auto found = impl_->vocab.find(character);
        require(found != impl_->vocab.end(),
                "character is not in the vocabulary");
        ids.push_back(found->second);
        if (config.add_blank) {
            ids.push_back(0);
        }
    }
    return ids;
}

Result Model::synthesize(const std::string& text,
                         const Options& options) const {
    require(options.speed > 0.0f, "speed must be positive");
    Result result;
    result.token_ids = tokenize(text);
    const int text_tokens = static_cast<int>(result.token_ids.size());
    const int hidden = impl_->config.hidden_size;
    const int flow_size = impl_->config.flow_size;
    const auto start = std::chrono::steady_clock::now();

    std::vector<float> prior_means;
    std::vector<float> prior_log_variances;
    const std::vector<float> last_hidden =
        impl_->encode_text(result.token_ids, prior_means, prior_log_variances);
    const auto after_encoder = std::chrono::steady_clock::now();

    std::vector<float> duration_hidden;
    transpose_to_channel_major(last_hidden, text_tokens, hidden,
                               duration_hidden);
    std::mt19937_64 rng(options.seed);
    std::vector<int> durations;
    duration_predictor(impl_->duration, duration_hidden, hidden, text_tokens,
                       options.speed, options.noise_scale_duration, rng,
                       durations);
    const auto after_duration = std::chrono::steady_clock::now();

    std::vector<float> prior_means_expanded;
    std::vector<float> prior_log_variances_expanded;
    int64_t frames = 0;
    repeat_prior(prior_means, prior_log_variances, durations, flow_size,
                 prior_means_expanded, prior_log_variances_expanded, frames);
    if (options.noise_scale > 0.0f) {
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (size_t i = 0; i < prior_means_expanded.size(); ++i) {
            prior_means_expanded[i] +=
                normal(rng) * std::exp(prior_log_variances_expanded[i]) *
                options.noise_scale;
        }
    }
    require(frames <= std::numeric_limits<int>::max(),
            "synthesized sequence is too long");

    const std::vector<float> spectrogram = flow_reverse(
        impl_->flow, prior_means_expanded, flow_size, static_cast<int>(frames));
    const auto after_flow = std::chrono::steady_clock::now();

    result.waveform = decoder_forward(
        impl_->decoder, spectrogram, static_cast<int>(frames), options.profile);
    const auto after_decoder = std::chrono::steady_clock::now();

    const auto elapsed = [](const auto& begin, const auto& end) {
        return std::chrono::duration<double, std::milli>(end - begin).count();
    };
    result.timings.encoder_ms = elapsed(start, after_encoder);
    result.timings.duration_ms = elapsed(after_encoder, after_duration);
    result.timings.flow_ms = elapsed(after_duration, after_flow);
    result.timings.decoder_ms = elapsed(after_flow, after_decoder);
    result.timings.total_ms = elapsed(start, after_decoder);
    result.timings.text_tokens = text_tokens;
    result.timings.frames = frames;
    result.timings.samples = static_cast<int64_t>(result.waveform.size());
    return result;
}

}  // namespace aural::mms_tts
