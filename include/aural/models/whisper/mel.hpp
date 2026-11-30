#pragma once

#include <vector>

namespace aural::whisper {

inline constexpr int kSampleRate = 16000;
inline constexpr int kChunkSamples = 30 * kSampleRate;
inline constexpr int kNfft = 400;
inline constexpr int kHopLength = 160;
inline constexpr int kMelBins = 80;
inline constexpr int kMelFreqBins = 201;
inline constexpr int kMelFrames = 3000;

// OpenAI Whisper log-mel spectrogram. Input is mono float32 at 16 kHz; it is
// zero-padded or truncated to a 30 second window. Output is [80, 3000],
// row-major (mel bin, frame).
std::vector<float> log_mel_spectrogram(const std::vector<float>& samples);

}  // namespace aural::whisper
