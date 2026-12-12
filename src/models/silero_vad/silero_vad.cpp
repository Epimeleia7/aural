#include "aural/models/silero_vad/silero_vad.hpp"

#include "aural/common/audio.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace aural::silero_vad {

namespace {

constexpr int kGateCount = 4 * kStateSize;
constexpr int kPaddedSamples =
    kContextSamples + kWindowSamples + kContextSamples;
constexpr int kFrameCount = (kPaddedSamples - kFftSize) / kHopSamples + 1;
constexpr int kEncoderOutputs[4] = {128, 64, 64, 128};
constexpr int kEncoderInputs[4] = {kFrequencyBins, kEncoderOutputs[0],
                                   kEncoderOutputs[1], kEncoderOutputs[2]};
constexpr int kEncoderKernel = 3;
constexpr int kEncoderStrides[4] = {1, 2, 2, 1};
constexpr int kEncoderInputLengths[4] = {kFrameCount, 4, 2, 1};
constexpr int kEncoderOutputLengths[4] = {kFrameCount, 2, 1, 1};
constexpr int kSpectrumRows = 2 * kFrequencyBins;

constexpr size_t element_count(int rows, int cols) {
    return static_cast<size_t>(rows) * static_cast<size_t>(cols);
}

constexpr size_t kConv0Elements =
    element_count(kEncoderOutputs[0], kEncoderOutputLengths[0]);
constexpr size_t kConv1Elements =
    element_count(kEncoderOutputs[1], kEncoderOutputLengths[1]);
constexpr size_t kConv2Elements =
    element_count(kEncoderOutputs[2], kEncoderOutputLengths[2]);
constexpr size_t kConv3Elements =
    element_count(kEncoderOutputs[3], kEncoderOutputLengths[3]);
constexpr size_t kMagnitudeElements =
    element_count(kFrequencyBins, kFrameCount);
constexpr size_t kWindowElements = element_count(kFftSize, kFrameCount);
constexpr size_t kSpectrumElements = element_count(kSpectrumRows, kFrameCount);
constexpr size_t kPatchElements =
    element_count(kEncoderInputs[0], kEncoderKernel) *
    static_cast<size_t>(kEncoderOutputLengths[0]);

void require_shape(const Tensor& tensor, std::initializer_list<int64_t> dims,
                   const std::string& name) {
    require(tensor.shape() == Shape(dims), "unexpected shape for " + name);
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void conv1d_relu(const Tensor& weight, const Tensor& bias, const float* input,
                 int in_channels, int in_length, int stride, int out_length,
                 float* patches, float* output) {
    const int out_channels = static_cast<int>(weight.size(0));
    const int kernel = static_cast<int>(weight.size(2));
    const int patch_columns = in_channels * kernel;
    for (int t = 0; t < out_length; ++t) {
        for (int c = 0; c < in_channels; ++c) {
            const float* channel_input =
                input + static_cast<int64_t>(c) * in_length;
            for (int k = 0; k < kernel; ++k) {
                const int position = t * stride + k - 1;
                patches[static_cast<int64_t>(c) * kernel * out_length +
                        static_cast<int64_t>(k) * out_length + t] =
                    (position >= 0 && position < in_length)
                        ? channel_input[position]
                        : 0.0f;
            }
        }
    }
    gemm_f32(weight.data(), patches, output, out_channels, out_length,
             patch_columns);
    for (int o = 0; o < out_channels; ++o) {
        const float bias_value = bias.data()[o];
        for (int t = 0; t < out_length; ++t) {
            const int64_t index = static_cast<int64_t>(o) * out_length + t;
            const float value = output[index] + bias_value;
            output[index] = value > 0.0f ? value : 0.0f;
        }
    }
}

void stft_magnitude(const Tensor& basis, const float* padded, int frames,
                    float* windows, float* spectrum, float* output) {
    for (int frame = 0; frame < frames; ++frame) {
        for (int k = 0; k < kFftSize; ++k) {
            windows[static_cast<int64_t>(k) * frames + frame] =
                padded[frame * kHopSamples + k];
        }
    }
    gemm_f32(basis.data(), windows, spectrum, kSpectrumRows, frames, kFftSize);
    for (int bin = 0; bin < kFrequencyBins; ++bin) {
        for (int frame = 0; frame < frames; ++frame) {
            const int64_t real_index =
                static_cast<int64_t>(bin) * frames + frame;
            const int64_t imag_index =
                static_cast<int64_t>(kFrequencyBins + bin) * frames + frame;
            const float real = spectrum[real_index];
            const float imag = spectrum[imag_index];
            output[real_index] = std::sqrt(real * real + imag * imag);
        }
    }
}

int64_t floor_div2(int64_t value) {
    return value >= 0 ? value / 2 : -((-value + 1) / 2);
}

}  // namespace

struct Model::Impl {
    Config config;
    std::unique_ptr<SafetensorsFile> safetensors;
    std::unique_ptr<WeightFile> audw;

    Tensor stft;
    std::array<Tensor, 4> conv_weight;
    std::array<Tensor, 4> conv_bias;
    Tensor lstm_weight_ih;
    Tensor lstm_weight_hh;
    std::vector<float> lstm_bias;
    Tensor head_weight;
    Tensor head_bias;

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

    void load_weights() {
        stft = tensor("stft.forward_basis_buffer");
        require_shape(stft, {kSpectrumRows, 1, kFftSize},
                      "stft.forward_basis_buffer");

        for (int i = 0; i < 4; ++i) {
            const std::string base =
                "encoder." + std::to_string(i) + ".reparam_conv";
            conv_weight[static_cast<size_t>(i)] = tensor(base + ".weight");
            conv_bias[static_cast<size_t>(i)] = tensor(base + ".bias");
            require_shape(
                conv_weight[static_cast<size_t>(i)],
                {kEncoderOutputs[i], kEncoderInputs[i], kEncoderKernel},
                base + ".weight");
            require_shape(conv_bias[static_cast<size_t>(i)],
                          {kEncoderOutputs[i]}, base + ".bias");
        }

        lstm_weight_ih = tensor("decoder.rnn.weight_ih");
        lstm_weight_hh = tensor("decoder.rnn.weight_hh");
        const Tensor bias_ih = tensor("decoder.rnn.bias_ih");
        const Tensor bias_hh = tensor("decoder.rnn.bias_hh");
        require_shape(lstm_weight_ih, {kGateCount, kStateSize},
                      "decoder.rnn.weight_ih");
        require_shape(lstm_weight_hh, {kGateCount, kStateSize},
                      "decoder.rnn.weight_hh");
        require_shape(bias_ih, {kGateCount}, "decoder.rnn.bias_ih");
        require_shape(bias_hh, {kGateCount}, "decoder.rnn.bias_hh");
        lstm_bias.resize(kGateCount);
        for (int i = 0; i < kGateCount; ++i) {
            lstm_bias[static_cast<size_t>(i)] =
                bias_ih.data()[i] + bias_hh.data()[i];
        }

        head_weight = tensor("decoder.decoder.2.weight");
        head_bias = tensor("decoder.decoder.2.bias");
        require_shape(head_weight, {1, kStateSize, 1},
                      "decoder.decoder.2.weight");
        require_shape(head_bias, {1}, "decoder.decoder.2.bias");
    }
};

State::State() {
    reset();
}

void State::reset() {
    h.assign(kStateSize, 0.0f);
    c.assign(kStateSize, 0.0f);
    context.assign(kContextSamples, 0.0f);
}

Model::Model() = default;
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

Model Model::load(const std::filesystem::path& model_dir, bool verbose) {
    auto impl = std::make_unique<Impl>();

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
            " (run tools/export_silero_vad.py to export the ONNX checkpoint)");
    }
    impl->config.parameters = parameters;
    impl->load_weights();

    if (verbose) {
        std::fprintf(stderr,
                     "vad: loaded %s (%lld parameters, %d-sample windows)\n",
                     impl->config.weights.c_str(),
                     static_cast<long long>(impl->config.parameters),
                     impl->config.window_samples);
    }

    Model model;
    model.impl_ = std::move(impl);
    return model;
}

const Config& Model::config() const {
    return impl_->config;
}

float Model::process(const float* chunk, State& state) const {
    require(chunk != nullptr, "null VAD audio chunk");
    require(state.h.size() == kStateSize && state.c.size() == kStateSize &&
                state.context.size() == kContextSamples,
            "VAD state is not initialized");
    const Impl& impl = *impl_;

    std::array<float, kContextSamples + kWindowSamples> input{};
    std::copy(state.context.begin(), state.context.end(), input.begin());
    std::copy(chunk, chunk + kWindowSamples, input.begin() + kContextSamples);

    std::array<float, kPaddedSamples> padded{};
    std::copy(input.begin(), input.end(), padded.begin());
    const size_t context_base = static_cast<size_t>(kContextSamples) +
                                static_cast<size_t>(kWindowSamples);
    for (int i = 0; i < kContextSamples; ++i) {
        const size_t offset = static_cast<size_t>(i);
        padded[context_base + offset] = input[context_base - 2 - offset];
    }

    std::array<float, kMagnitudeElements> magnitude{};
    std::array<float, kWindowElements> windows{};
    std::array<float, kSpectrumElements> spectrum{};
    stft_magnitude(impl.stft, padded.data(), kFrameCount, windows.data(),
                   spectrum.data(), magnitude.data());

    std::array<float, kConv0Elements> conv0{};
    std::array<float, kConv1Elements> conv1{};
    std::array<float, kConv2Elements> conv2{};
    std::array<float, kConv3Elements> conv3{};
    std::array<float, kPatchElements> patches{};

    conv1d_relu(impl.conv_weight[0], impl.conv_bias[0], magnitude.data(),
                kEncoderInputs[0], kEncoderInputLengths[0], kEncoderStrides[0],
                kEncoderOutputLengths[0], patches.data(), conv0.data());
    conv1d_relu(impl.conv_weight[1], impl.conv_bias[1], conv0.data(),
                kEncoderInputs[1], kEncoderInputLengths[1], kEncoderStrides[1],
                kEncoderOutputLengths[1], patches.data(), conv1.data());
    conv1d_relu(impl.conv_weight[2], impl.conv_bias[2], conv1.data(),
                kEncoderInputs[2], kEncoderInputLengths[2], kEncoderStrides[2],
                kEncoderOutputLengths[2], patches.data(), conv2.data());
    conv1d_relu(impl.conv_weight[3], impl.conv_bias[3], conv2.data(),
                kEncoderInputs[3], kEncoderInputLengths[3], kEncoderStrides[3],
                kEncoderOutputLengths[3], patches.data(), conv3.data());

    std::array<float, kGateCount> gates{};
    std::array<float, kGateCount> recurrent{};
    gemv_f32(impl.lstm_weight_ih.data(), conv3.data(), impl.lstm_bias.data(),
             gates.data(), kGateCount, kStateSize);
    gemv_f32(impl.lstm_weight_hh.data(), state.h.data(), nullptr,
             recurrent.data(), kGateCount, kStateSize);
    for (int i = 0; i < kGateCount; ++i) {
        gates[static_cast<size_t>(i)] += recurrent[static_cast<size_t>(i)];
    }
    const size_t gate_stride = static_cast<size_t>(kStateSize);
    for (int i = 0; i < kStateSize; ++i) {
        const size_t index = static_cast<size_t>(i);
        const float input_gate = sigmoid(gates[index]);
        const float forget_gate = sigmoid(gates[gate_stride + index]);
        const float cell_gate = std::tanh(gates[2 * gate_stride + index]);
        const float output_gate = sigmoid(gates[3 * gate_stride + index]);
        const float cell =
            forget_gate * state.c[index] + input_gate * cell_gate;
        state.c[index] = cell;
        state.h[index] = output_gate * std::tanh(cell);
    }

    float logit = impl.head_bias.data()[0];
    const float* head = impl.head_weight.data();
    for (int i = 0; i < kStateSize; ++i) {
        const float value = state.h[static_cast<size_t>(i)];
        logit += head[i] * (value > 0.0f ? value : 0.0f);
    }

    std::copy(input.end() - kContextSamples, input.end(),
              state.context.begin());
    return sigmoid(logit);
}

std::vector<float> Model::speech_probs(const std::vector<float>& samples,
                                       Timings* timings) const {
    State state;

    const int64_t total = static_cast<int64_t>(samples.size());
    const int64_t windows =
        total == 0 ? 0 : (total + kWindowSamples - 1) / kWindowSamples;
    std::vector<float> probs;
    probs.reserve(static_cast<size_t>(windows));
    std::array<float, kWindowSamples> chunk{};

    const auto start = std::chrono::steady_clock::now();
    for (int64_t offset = 0; offset < total; offset += kWindowSamples) {
        const int64_t count = std::min<int64_t>(kWindowSamples, total - offset);
        chunk.fill(0.0f);
        std::copy(samples.begin() + static_cast<std::ptrdiff_t>(offset),
                  samples.begin() + static_cast<std::ptrdiff_t>(offset + count),
                  chunk.begin());
        probs.push_back(process(chunk.data(), state));
    }
    const auto finish = std::chrono::steady_clock::now();

    if (timings != nullptr) {
        timings->probs_ms =
            std::chrono::duration<double, std::milli>(finish - start).count();
        timings->audio_samples = total;
        timings->windows = windows;
    }
    return probs;
}

Result Model::evaluate(const std::vector<float>& samples,
                       const Options& options) const {
    Result result;
    result.probs = speech_probs(samples, &result.timings);
    result.segments = speech_timestamps(
        result.probs, static_cast<int64_t>(samples.size()), options);
    return result;
}

std::vector<Segment> speech_timestamps(const std::vector<float>& probs,
                                       int64_t audio_samples,
                                       const Options& options) {
    require(audio_samples >= 0, "negative audio length");
    require(options.threshold >= 0.0f && options.threshold <= 1.0f,
            "VAD threshold must be in [0, 1]");
    require(options.neg_threshold <= 1.0f,
            "VAD negative threshold must not exceed 1");
    require(options.min_speech_ms >= 0 && options.min_silence_ms >= 0 &&
                options.speech_pad_ms >= 0 &&
                options.min_silence_at_max_speech_ms >= 0,
            "VAD durations must not be negative");

    const double sample_rate = static_cast<double>(kSampleRate);
    const double min_speech_samples =
        sample_rate * options.min_speech_ms / 1000.0;
    const double speech_pad_samples =
        sample_rate * options.speech_pad_ms / 1000.0;
    const double max_speech_samples =
        options.max_speech_s > 0.0f
            ? sample_rate * static_cast<double>(options.max_speech_s) -
                  kWindowSamples - 2.0 * speech_pad_samples
            : std::numeric_limits<double>::infinity();
    const double min_silence_samples =
        sample_rate * options.min_silence_ms / 1000.0;
    const double min_silence_at_max_speech_samples =
        sample_rate * options.min_silence_at_max_speech_ms / 1000.0;

    const float threshold = options.threshold;
    const float neg_threshold = options.neg_threshold >= 0.0f
                                  ? options.neg_threshold
                                  : std::max(threshold - 0.15f, 0.01f);

    bool triggered = false;
    std::vector<Segment> speeches;
    Segment current;
    current.start = -1;
    int64_t temp_end = 0;
    int64_t prev_end = 0;
    int64_t next_start = 0;
    std::vector<std::pair<int64_t, int64_t>> possible_ends;

    for (size_t index = 0; index < probs.size(); ++index) {
        const int64_t current_sample =
            static_cast<int64_t>(index) * kWindowSamples;
        const float probability = probs[index];

        if (probability >= threshold && temp_end != 0) {
            const int64_t silence = current_sample - temp_end;
            if (static_cast<double>(silence) >
                min_silence_at_max_speech_samples) {
                possible_ends.emplace_back(temp_end, silence);
            }
            temp_end = 0;
            if (next_start < prev_end) {
                next_start = current_sample;
            }
        }

        if (probability >= threshold && !triggered) {
            triggered = true;
            current.start = current_sample;
            continue;
        }

        if (triggered && static_cast<double>(current_sample - current.start) >
                             max_speech_samples) {
            if (options.use_max_possible_silence && !possible_ends.empty()) {
                const auto best =
                    std::max_element(possible_ends.begin(), possible_ends.end(),
                                     [](const std::pair<int64_t, int64_t>& a,
                                        const std::pair<int64_t, int64_t>& b) {
                                         return a.second < b.second;
                                     });
                prev_end = best->first;
                const int64_t duration = best->second;
                current.end = prev_end;
                speeches.push_back(current);
                current.start = -1;
                next_start = prev_end + duration;
                if (next_start < prev_end + current_sample) {
                    current.start = next_start;
                } else {
                    triggered = false;
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                possible_ends.clear();
            } else if (prev_end != 0) {
                current.end = prev_end;
                speeches.push_back(current);
                current.start = -1;
                if (next_start < prev_end) {
                    triggered = false;
                } else {
                    current.start = next_start;
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                possible_ends.clear();
            } else {
                current.end = current_sample;
                speeches.push_back(current);
                current.start = -1;
                if (temp_end != 0 || probability < neg_threshold) {
                    triggered = false;
                } else {
                    current.start = current_sample;
                }
                prev_end = 0;
                next_start = 0;
                temp_end = 0;
                possible_ends.clear();
                continue;
            }
        }

        if (probability < neg_threshold && triggered) {
            if (temp_end == 0) {
                temp_end = current_sample;
            }
            const int64_t silence_now = current_sample - temp_end;
            if (!options.use_max_possible_silence &&
                static_cast<double>(silence_now) >
                    min_silence_at_max_speech_samples) {
                prev_end = temp_end;
            }
            if (static_cast<double>(silence_now) < min_silence_samples) {
                continue;
            }
            current.end = temp_end;
            if (static_cast<double>(current.end - current.start) >
                min_speech_samples) {
                speeches.push_back(current);
            }
            current.start = -1;
            prev_end = 0;
            next_start = 0;
            temp_end = 0;
            triggered = false;
            possible_ends.clear();
            continue;
        }
    }

    if (current.start >= 0 &&
        static_cast<double>(audio_samples - current.start) >
            min_speech_samples) {
        current.end = audio_samples;
        speeches.push_back(current);
    }

    for (size_t i = 0; i < speeches.size(); ++i) {
        if (i == 0) {
            speeches[i].start = static_cast<int64_t>(
                std::max(0.0, static_cast<double>(speeches[i].start) -
                                  speech_pad_samples));
        }
        if (i + 1 != speeches.size()) {
            const int64_t silence = speeches[i + 1].start - speeches[i].end;
            if (static_cast<double>(silence) < 2.0 * speech_pad_samples) {
                const int64_t half = floor_div2(silence);
                speeches[i].end += half;
                speeches[i + 1].start = static_cast<int64_t>(
                    std::max(0.0, static_cast<double>(speeches[i + 1].start) -
                                      static_cast<double>(half)));
            } else {
                speeches[i].end = static_cast<int64_t>(std::min(
                    static_cast<double>(audio_samples),
                    static_cast<double>(speeches[i].end) + speech_pad_samples));
                speeches[i + 1].start = static_cast<int64_t>(
                    std::max(0.0, static_cast<double>(speeches[i + 1].start) -
                                      speech_pad_samples));
            }
        } else {
            speeches[i].end = static_cast<int64_t>(std::min(
                static_cast<double>(audio_samples),
                static_cast<double>(speeches[i].end) + speech_pad_samples));
        }
    }

    return speeches;
}

}  // namespace aural::silero_vad
