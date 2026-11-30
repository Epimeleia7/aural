#include "aural/models/whisper/json.hpp"
#include "aural/models/whisper/mel.hpp"
#include "aural/models/whisper/tokenizer.hpp"
#include "aural/models/whisper/whisper.hpp"

#include "aural/common/audio.hpp"
#include "aural/common/base.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace aural;
using namespace aural::whisper;

int g_failures = 0;

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::cerr << "CHECK failed: " #condition " at " << __FILE__ << ":" \
                      << __LINE__ << "\n";                                     \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

std::filesystem::path temp_path(const std::string& name) {
    static uint64_t counter = 0;
    const auto stamp =
        std::chrono::high_resolution_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           ("aural_whisper_test_" + std::to_string(stamp) + "_" +
            std::to_string(counter++) + "_" + name);
}

void write_file(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << text;
    if (!out) {
        throw std::runtime_error("cannot write " + path.string());
    }
}

void test_json() {
    const Json value = Json::parse(
        R"({"a": 1, "b": [true, false, null], "c": {"d": "e\u0120"}})");
    CHECK(value.is_object());
    CHECK(value.at("a").as_int() == 1);
    CHECK(value.at("b").is_array());
    CHECK(value.at("b").array.size() == 3);
    CHECK(value.at("b").array[0].as_bool());
    CHECK(!value.at("b").array[1].as_bool());
    CHECK(value.at("c").at("d").as_string() == "e\xc4\xa0");
}

void test_tokenizer() {
    const auto vocab = temp_path("vocab.json");
    const auto added = temp_path("added_tokens.json");
    write_file(vocab, R"({"hello": 0, "\u0120world": 1, "<|endoftext|>": 2})");
    write_file(added, R"({"<|startoftranscript|>": 3, "<|en|>": 4})");
    const Tokenizer tokenizer = Tokenizer::load(vocab, added);
    CHECK(tokenizer.vocab_size() == 5);
    CHECK(tokenizer.id("hello") == 0);
    CHECK(tokenizer.id("<|en|>") == 4);
    CHECK(tokenizer.is_special(2));
    CHECK(tokenizer.is_special(3));
    CHECK(!tokenizer.is_special(0));
    CHECK(tokenizer.decode({0, 1}) == "hello world");
    CHECK(tokenizer.decode({3, 0, 4}) == "hello");
    std::filesystem::remove(vocab);
    std::filesystem::remove(added);
}

void test_mel() {
    // Silence has the clamp floor everywhere.
    const std::vector<float> silence(kSampleRate, 0.0f);
    const std::vector<float> mel = log_mel_spectrogram(silence);
    CHECK(static_cast<int>(mel.size()) == kMelBins * kMelFrames);
    bool finite = true;
    float minimum = mel[0];
    float maximum = mel[0];
    for (float value : mel) {
        if (!std::isfinite(value)) {
            finite = false;
        }
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
    }
    CHECK(finite);
    CHECK(std::fabs(maximum - minimum) < 1e-5f);

    // A 1 kHz tone should put its energy in the middle mel bands, not in the
    // lowest or highest band.
    std::vector<float> tone(kSampleRate, 0.0f);
    for (size_t i = 0; i < tone.size(); ++i) {
        tone[i] = 0.5f * std::sin(2.0f * 3.14159265358979323846f * 1000.0f *
                                  static_cast<float>(i) / kSampleRate);
    }
    const std::vector<float> tone_mel = log_mel_spectrogram(tone);
    int best_bin = 0;
    float best_value = -1e30f;
    for (int bin = 0; bin < kMelBins; ++bin) {
        float sum = 0.0f;
        for (int frame = 100; frame < 200; ++frame) {
            sum += tone_mel[static_cast<size_t>(bin) *
                                static_cast<size_t>(kMelFrames) +
                            static_cast<size_t>(frame)];
        }
        if (sum > best_value) {
            best_value = sum;
            best_bin = bin;
        }
    }
    CHECK(best_bin > 5 && best_bin < 75);
}

void test_model_optional() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* model_dir = std::getenv("AURAL_WHISPER_MODEL");
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* audio_path = std::getenv("AURAL_WHISPER_AUDIO");
    if (model_dir == nullptr || audio_path == nullptr) {
        std::cout << "model test skipped (set AURAL_WHISPER_MODEL and "
                     "AURAL_WHISPER_AUDIO)\n";
        return;
    }
    const Model model = Model::load(model_dir, {});
    const AudioClip clip = read_wav(audio_path);
    if (clip.channels != 1 || clip.sample_rate != kSampleRate) {
        std::cerr << "model test requires 16 kHz mono WAV\n";
        return;
    }
    const TranscribeResult result = model.transcribe(clip.samples, {});
    std::cout << "model transcript: " << result.text << "\n";
    CHECK(!result.text.empty());
}

}  // namespace

int main() {
    try {
        test_json();
        test_tokenizer();
        test_mel();
        test_model_optional();
    } catch (const std::exception& error) {
        std::cerr << "whisper test threw: " << error.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " whisper test(s) failed\n";
        return 1;
    }
    std::cout << "whisper tests passed\n";
    return 0;
}
