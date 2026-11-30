#pragma once

#include <vector>

namespace aural {

// Band-limited windowed-sinc resampler for audio preprocessing.
std::vector<float> resample_sinc(const std::vector<float>& interleaved,
                                 int input_rate, int output_rate, int channels,
                                 int radius = 16);

}  // namespace aural
