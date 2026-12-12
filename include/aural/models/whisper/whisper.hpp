#pragma once

#include "aural/common/tensor.hpp"
#include "aural/models/whisper/tokenizer.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace aural::whisper {

struct Config {
    int n_mels = 80;
    int n_audio_ctx = 1500;
    int n_audio_state = 512;
    int n_audio_head = 8;
    int n_audio_layer = 6;
    int n_vocab = 51865;
    int n_text_ctx = 448;
    int n_text_state = 512;
    int n_text_head = 8;
    int n_text_layer = 6;
    int n_fft = 400;
    int hop_length = 160;
    int sample_rate = 16000;
    std::vector<int> suppress_tokens;
    std::vector<int> begin_suppress_tokens;

    static Config load(const std::filesystem::path& model_dir);
};

struct ModelOptions {
    // Quantize F32 linear weights to Q8 while loading. Ignored for tensors that
    // are already stored as Q8 in a .audw file.
    bool quantize_q8 = false;
    bool verbose = false;
};

struct TranscribeOptions {
    std::string language = "en";
    std::string task = "transcribe";  // "transcribe" or "translate"
    int max_tokens = 448;
    bool verbose = false;
};

struct Timings {
    double mel_ms = 0.0;
    double encode_ms = 0.0;
    double decode_ms = 0.0;
    int64_t audio_samples = 0;
    int64_t audio_chunks = 0;
    int64_t tokens = 0;
};

struct TranscribeResult {
    std::string text;
    std::vector<int> tokens;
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
                      const ModelOptions& options = {});

    const Config& config() const;
    const Tokenizer& tokenizer() const;

    // Input mel from log_mel_spectrogram(): [80, 3000], row-major.
    // Output [1500, d_model].
    Tensor encode(const std::vector<float>& mel) const;

    // Transcribes mono float32 PCM at 16 kHz. Audio longer than 30 seconds is
    // processed as independent 30-second chunks.
    TranscribeResult transcribe(const std::vector<float>& samples,
                                const TranscribeOptions& options = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

int cli_main(int argc, char** argv);

}  // namespace aural::whisper
