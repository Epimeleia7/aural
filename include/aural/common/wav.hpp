#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace aural {

struct AudioClip {
    int sample_rate = 0;
    int channels = 0;
    std::vector<float> samples;  // interleaved, nominal range [-1, 1]

    int64_t frames() const {
        return channels > 0 ? static_cast<int64_t>(samples.size()) / channels
                            : 0;
    }
    bool empty() const { return samples.empty(); }
};

// Reads PCM 8/16/24/32-bit and IEEE float32 WAV files. Sample data is converted
// to interleaved float32. Only RIFF/WAVE (little-endian) is accepted.
AudioClip read_wav(const std::filesystem::path& path);

// Reads a WAV file, averages all channels to mono, and resamples to the target
// sample rate when necessary.
std::vector<float> read_wav_mono(const std::filesystem::path& path,
                                 int sample_rate);

void write_wav_pcm16(const std::filesystem::path& path,
                     const std::vector<float>& interleaved, int sample_rate,
                     int channels);
void write_wav_f32(const std::filesystem::path& path,
                   const std::vector<float>& interleaved, int sample_rate,
                   int channels);

}  // namespace aural
