#include "aural/common/resample.hpp"

#include "aural/common/base.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace aural {

namespace {

constexpr float kPi = 3.14159265358979323846f;

float sinc(float x) {
    if (std::fabs(x) < 1e-8f) {
        return 1.0f;
    }
    const float px = kPi * x;
    return std::sin(px) / px;
}

}  // namespace

std::vector<float> resample_sinc(const std::vector<float>& interleaved,
                                 int input_rate, int output_rate, int channels,
                                 int radius) {
    require(input_rate > 0 && output_rate > 0,
            "resample rates must be positive");
    require(channels > 0, "resample channel count must be positive");
    require(radius > 0, "resample kernel radius must be positive");
    require(interleaved.size() % static_cast<size_t>(channels) == 0,
            "resample input is not frame aligned");
    if (interleaved.empty() || input_rate == output_rate) {
        return interleaved;
    }

    const int64_t input_frames =
        static_cast<int64_t>(interleaved.size()) / channels;
    const int64_t output_frames = std::max<int64_t>(
        1, (input_frames * output_rate + input_rate / 2) / input_rate);
    const double ratio = static_cast<double>(input_rate) / output_rate;
    const float cutoff =
        0.95f * std::min(1.0f, static_cast<float>(output_rate) /
                                   static_cast<float>(input_rate));
    const float radius_f = static_cast<float>(radius);
    std::vector<float> output(static_cast<size_t>(output_frames) *
                              static_cast<size_t>(channels));

    for (int64_t out_frame = 0; out_frame < output_frames; ++out_frame) {
        const double position = static_cast<double>(out_frame) * ratio;
        const int64_t first =
            static_cast<int64_t>(std::floor(position)) - radius + 1;
        const int64_t last = static_cast<int64_t>(std::ceil(position)) + radius;
        for (int ch = 0; ch < channels; ++ch) {
            float weighted = 0.0f;
            float weight_sum = 0.0f;
            for (int64_t n = first; n <= last; ++n) {
                const float t =
                    static_cast<float>(position - static_cast<double>(n));
                if (std::fabs(t) > radius_f) {
                    continue;
                }
                const float window =
                    0.5f * (1.0f + std::cos(kPi * t / radius_f));
                const float coefficient = cutoff * sinc(cutoff * t) * window;
                const int64_t source = std::max<int64_t>(
                    0, std::min<int64_t>(input_frames - 1, n));
                weighted +=
                    interleaved[static_cast<size_t>(source * channels + ch)] *
                    coefficient;
                weight_sum += coefficient;
            }
            output[static_cast<size_t>(out_frame * channels + ch)] =
                std::fabs(weight_sum) > 1e-12f
                    ? weighted / weight_sum
                    : interleaved[static_cast<size_t>(ch)];
        }
    }
    return output;
}

}  // namespace aural
