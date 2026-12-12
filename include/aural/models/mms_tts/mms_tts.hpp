#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace aural::mms_tts {

struct Config {
    int sample_rate = 16000;
    int hidden_size = 192;
    int ffn_dim = 768;
    int num_attention_heads = 2;
    int num_hidden_layers = 6;
    int flow_size = 192;
    int vocab_size = 0;
    int window_size = 4;
    float speaking_rate = 1.0f;
    float noise_scale = 0.0f;
    float noise_scale_duration = 0.0f;
    bool add_blank = true;
    bool normalize = true;
    bool phonemize = false;
    bool is_uroman = false;
    int64_t parameters = 0;
    std::string weights;
};

struct Options {
    // 1.0 is the checkpoint's speaking rate; larger is faster.
    float speed = 1.0f;
    // Zero produces deterministic, reproducible audio. The checkpoint defaults
    // are non-zero and intentionally stochastic.
    float noise_scale = 0.0f;
    float noise_scale_duration = 0.0f;
    uint64_t seed = 1234;
    // Print per-stage decoder timings to stderr.
    bool profile = false;
};

struct Timings {
    double encoder_ms = 0.0;
    double duration_ms = 0.0;
    double flow_ms = 0.0;
    double decoder_ms = 0.0;
    double total_ms = 0.0;
    int64_t text_tokens = 0;
    int64_t frames = 0;
    int64_t samples = 0;
};

struct Result {
    std::vector<float> waveform;
    std::vector<int> token_ids;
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

    // Character-level MMS-TTS tokenizer: lowercase, drop characters outside the
    // vocabulary, and optionally insert blank token 0 between characters.
    std::vector<int> tokenize(const std::string& text) const;

    // Synthesizes mono 16 kHz PCM.
    Result synthesize(const std::string& text,
                      const Options& options = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

int cli_main(int argc, char** argv);

}  // namespace aural::mms_tts
