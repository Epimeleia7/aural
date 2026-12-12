#include "aural/models/silero_vad/silero_vad.hpp"

#include "aural/common/audio.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using namespace aural;
using namespace aural::silero_vad;

int g_failures = 0;

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::cerr << "CHECK failed: " #condition " at " << __FILE__ << ":" \
                      << __LINE__ << "\n";                                     \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

void check_segments(const std::vector<Segment>& actual,
                    const std::vector<Segment>& expected, const char* name) {
    if (actual.size() != expected.size()) {
        std::cerr << name << ": expected " << expected.size()
                  << " segments, got " << actual.size() << "\n";
        ++g_failures;
        return;
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i].start != expected[i].start ||
            actual[i].end != expected[i].end) {
            std::cerr << name << ": segment " << i << " expected "
                      << expected[i].start << ".." << expected[i].end
                      << ", got " << actual[i].start << ".." << actual[i].end
                      << "\n";
            ++g_failures;
        }
    }
}

int64_t windows_to_samples(int64_t windows) {
    return windows * kWindowSamples;
}

void test_timestamps_basic() {
    const std::vector<float> probs = {0.1f, 0.6f, 0.7f, 0.2f,
                                      0.1f, 0.8f, 0.9f, 0.1f};
    Options options;
    options.min_speech_ms = 0;
    options.min_silence_ms = 0;
    options.speech_pad_ms = 0;
    check_segments(speech_timestamps(probs, windows_to_samples(8), options),
                   {{512, 1536}, {2560, 3584}}, "basic");
}

void test_timestamps_padding() {
    std::vector<float> probs(70, 0.1f);
    for (size_t i = 10; i < 30; ++i) {
        probs[i] = 0.7f;
    }
    for (size_t i = 40; i < 60; ++i) {
        probs[i] = 0.8f;
    }
    check_segments(speech_timestamps(probs, windows_to_samples(70), {}),
                   {{4640, 15840}, {20000, 31200}}, "padding");
}

void test_timestamps_min_speech() {
    std::vector<float> probs(70, 0.1f);
    for (size_t i = 10; i < 30; ++i) {
        probs[i] = 0.7f;
    }
    for (size_t i = 40; i < 60; ++i) {
        probs[i] = 0.8f;
    }
    Options options;
    options.min_speech_ms = 2000;
    CHECK(speech_timestamps(probs, windows_to_samples(70), options).empty());
}

void test_timestamps_max_speech() {
    std::vector<float> probs(5, 0.1f);
    probs.insert(probs.end(), 3, 0.7f);
    probs.insert(probs.end(), 2, 0.1f);
    probs.insert(probs.end(), 20, 0.8f);
    probs.insert(probs.end(), 10, 0.1f);
    CHECK(probs.size() == 40);

    Options options;
    options.max_speech_s = 0.5f;
    check_segments(speech_timestamps(probs, windows_to_samples(40), options),
                   {{2080, 9216}, {9216, 16352}}, "max speech");

    options.use_max_possible_silence = false;
    std::vector<float> legacy(20, 0.7f);
    legacy.insert(legacy.end(), 2, 0.1f);
    legacy.insert(legacy.end(), 20, 0.8f);
    check_segments(speech_timestamps(legacy, windows_to_samples(42), options),
                   {{0, 6656}, {6656, 13312}, {13312, 20448}},
                   "max speech legacy");
}

void test_state_reset() {
    State state;
    state.h.assign(kStateSize, 1.0f);
    state.c.assign(kStateSize, 1.0f);
    state.context.assign(kContextSamples, 1.0f);
    state.reset();
    bool zero = true;
    for (float value : state.h) {
        zero = zero && value == 0.0f;
    }
    for (float value : state.c) {
        zero = zero && value == 0.0f;
    }
    for (float value : state.context) {
        zero = zero && value == 0.0f;
    }
    CHECK(zero);
    CHECK(state.h.size() == kStateSize);
    CHECK(state.c.size() == kStateSize);
    CHECK(state.context.size() == kContextSamples);
}

void test_model_optional() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* model_dir = std::getenv("AURAL_VAD_MODEL");
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* audio_path = std::getenv("AURAL_VAD_AUDIO");
    if (model_dir == nullptr || audio_path == nullptr) {
        std::cout << "model test skipped (set AURAL_VAD_MODEL and "
                     "AURAL_VAD_AUDIO)\n";
        return;
    }
    const Model model = Model::load(model_dir, true);
    const AudioClip clip = read_wav(audio_path);
    if (clip.channels != 1 || clip.sample_rate != kSampleRate) {
        std::cerr << "model test requires 16 kHz mono WAV\n";
        return;
    }
    const Result result = model.evaluate(clip.samples, {});
    CHECK(result.probs.size() ==
          (clip.samples.size() + kWindowSamples - 1) / kWindowSamples);
    CHECK(!result.segments.empty());
    CHECK(std::isfinite(result.probs.front()));

    State state;
    std::array<float, kWindowSamples> chunk{};
    for (size_t window = 0; window < result.probs.size() && window < 2;
         ++window) {
        chunk.fill(0.0f);
        const size_t begin = window * kWindowSamples;
        const size_t count =
            std::min<size_t>(kWindowSamples, clip.samples.size() - begin);
        std::copy(clip.samples.begin() + static_cast<std::ptrdiff_t>(begin),
                  clip.samples.begin() +
                      static_cast<std::ptrdiff_t>(begin + count),
                  chunk.begin());
        const float streamed = model.process(chunk.data(), state);
        CHECK(std::fabs(streamed - result.probs[window]) < 1e-6f);
    }

    std::cout << "vad segments: " << result.segments.size() << ", first "
              << result.segments.front().start << ".."
              << result.segments.front().end << " samples\n";
}

}  // namespace

int main() {
    try {
        test_timestamps_basic();
        test_timestamps_padding();
        test_timestamps_min_speech();
        test_timestamps_max_speech();
        test_state_reset();
        test_model_optional();
    } catch (const std::exception& error) {
        std::cerr << "vad test threw: " << error.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " vad test(s) failed\n";
        return 1;
    }
    std::cout << "vad tests passed\n";
    return 0;
}
