#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace aural::silero_vad {

// Silero VAD v5 at 16 kHz. The architecture is fixed by the checkpoint; the
// shapes below are validated while loading the weights.
constexpr int kSampleRate = 16000;
constexpr int kWindowSamples = 512;
constexpr int kContextSamples = 64;
constexpr int kStateSize = 128;
constexpr int kFftSize = 256;
constexpr int kHopSamples = 128;
constexpr int kFrequencyBins = 129;

struct Config {
    int sample_rate = kSampleRate;
    int window_samples = kWindowSamples;
    int context_samples = kContextSamples;
    int state_size = kStateSize;
    int fft_size = kFftSize;
    int hop_samples = kHopSamples;
    int frequency_bins = kFrequencyBins;
    int64_t parameters = 0;
    std::string weights;  // model.safetensors or model.audw
};

struct State {
    State();

    std::vector<float> h;        // [state_size]
    std::vector<float> c;        // [state_size]
    std::vector<float> context;  // [context_samples]

    void reset();
};

struct Options {
    float threshold = 0.5f;
    // Negative threshold used while a speech region is already active. A
    // negative value selects max(threshold - 0.15, 0.01), matching Silero.
    float neg_threshold = -1.0f;
    int min_speech_ms = 250;
    int min_silence_ms = 100;
    int speech_pad_ms = 30;
    float max_speech_s = 0.0f;  // <= 0 means unlimited
    int min_silence_at_max_speech_ms = 98;
    bool use_max_possible_silence = true;
};

struct Segment {
    int64_t start = 0;  // samples at 16 kHz
    int64_t end = 0;
};

struct Timings {
    double probs_ms = 0.0;
    int64_t audio_samples = 0;
    int64_t windows = 0;
};

struct Result {
    std::vector<float> probs;
    std::vector<Segment> segments;
    Timings timings;
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;

    static Model load(const std::filesystem::path& model_dir,
                      bool verbose = false);

    const Config& config() const;

    // Processes one window of exactly kWindowSamples samples. State carries the
    // LSTM hidden/cell values and the 64-sample context between calls.
    float process(const float* chunk, State& state) const;

    // Feeds mono 16 kHz PCM through the model and returns one probability per
    // 512-sample window. The final window is zero-padded.
    std::vector<float> speech_probs(const std::vector<float>& samples,
                                    Timings* timings = nullptr) const;

    // Convenience wrapper around speech_probs() and speech_timestamps().
    Result evaluate(const std::vector<float>& samples,
                    const Options& options = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Converts per-window probabilities into speech segments. This is a direct
// port of Silero's get_speech_timestamps_from_probs().
std::vector<Segment> speech_timestamps(const std::vector<float>& probs,
                                       int64_t audio_samples,
                                       const Options& options = {});

int cli_main(int argc, char** argv);

}  // namespace aural::silero_vad
