#include "aural/models/mms_tts/mms_tts.hpp"

#include "aural/common/audio.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using namespace aural;
using namespace aural::mms_tts;

int g_failures = 0;

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::cerr << "CHECK failed: " #condition " at " << __FILE__ << ":" \
                      << __LINE__ << "\n";                                     \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

void test_model_optional() {
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* model_dir = std::getenv("AURAL_TTS_MODEL");
    // NOLINTNEXTLINE(concurrency-mt-unsafe)
    const char* reference = std::getenv("AURAL_TTS_REF");
    if (model_dir == nullptr) {
        std::cout << "tts model test skipped (set AURAL_TTS_MODEL)\n";
        return;
    }
    const Model model = Model::load(model_dir, true);
    const std::vector<int> ids = model.tokenize("hello this is aural");
    CHECK(ids.size() == 39);
    CHECK(ids.front() == 0 && ids.back() == 0);
    CHECK(model.tokenize("Hello, THIS is Aural!") == ids);

    Options options;
    options.noise_scale = 0.0f;
    options.noise_scale_duration = 0.0f;
    const Result result = model.synthesize("hello this is aural", options);
    CHECK(!result.waveform.empty());
    CHECK(result.timings.frames == 109);
    CHECK(result.timings.samples == 27904);
    CHECK(result.timings.samples ==
          static_cast<int64_t>(result.waveform.size()));
    bool finite = true;
    for (float value : result.waveform) {
        finite = finite && std::isfinite(value);
    }
    CHECK(finite);

    if (reference != nullptr) {
        const SafetensorsFile file = SafetensorsFile::load(reference);
        const std::vector<float> expected = file.read_f32("waveform");
        CHECK(expected.size() == result.waveform.size());
        if (expected.size() == result.waveform.size()) {
            float maximum = 0.0f;
            for (size_t i = 0; i < expected.size(); ++i) {
                maximum = std::max(maximum,
                                   std::fabs(expected[i] - result.waveform[i]));
            }
            std::cout << "tts reference max abs diff: " << maximum << "\n";
            CHECK(maximum < 1e-4f);
        }
    }
}

}  // namespace

int main() {
    try {
        test_model_optional();
    } catch (const std::exception& error) {
        std::cerr << "tts test threw: " << error.what() << "\n";
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " tts test(s) failed\n";
        return 1;
    }
    std::cout << "tts tests passed\n";
    return 0;
}
