#include "aural/common/audio.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace aural;

int g_failures = 0;

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                    \
            std::cerr << "CHECK failed: " #condition " at " << __FILE__ << ":" \
                      << __LINE__ << "\n";                                     \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                 \
    do {                                                                      \
        const double va = static_cast<double>(a);                             \
        const double vb = static_cast<double>(b);                             \
        if (std::fabs(va - vb) > static_cast<double>(eps)) {                  \
            std::cerr << "CHECK_NEAR failed: " #a "=" << va << ", " #b "="    \
                      << vb << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

template <typename Fn>
bool throws(Fn&& fn) {
    try {
        fn();
    } catch (...) {
        return true;
    }
    return false;
}

std::filesystem::path temp_path(const std::string& name) {
    static uint64_t counter = 0;
    const auto stamp =
        std::chrono::high_resolution_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           ("aural_test_" + std::to_string(stamp) + "_" +
            std::to_string(counter++) + "_" + name);
}

void test_tensor() {
    Tensor t({2, 3});
    for (int64_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = static_cast<float>(i);
    }
    CHECK(t.rank() == 2);
    CHECK(t.size(0) == 2 && t.size(1) == 3);
    CHECK(t.strides() == Shape({3, 1}));
    CHECK(t.is_contiguous());
    CHECK_NEAR(t.at({1, 2}), 5.0f, 1e-9);
    CHECK(t.reshape({3, 2}).shape() == Shape({3, 2}));

    Tensor base = Tensor::from_data({6}, {0, 1, 2, 3, 4, 5});
    Tensor transposed = Tensor::view({2, 3}, {1, 2}, base.data());
    CHECK(!transposed.is_contiguous());
    CHECK_NEAR(transposed.at({1, 2}), 5.0f, 1e-9);
    Tensor dense = transposed.contiguous();
    const std::vector<float> expected = {0, 2, 4, 1, 3, 5};
    for (size_t i = 0; i < expected.size(); ++i) {
        CHECK_NEAR(dense.data()[i], expected[i], 1e-9);
    }
    Tensor strided_clone = transposed.clone();
    CHECK(strided_clone.is_contiguous());
    for (size_t i = 0; i < expected.size(); ++i) {
        CHECK_NEAR(strided_clone.data()[i], expected[i], 1e-9);
    }
    CHECK(throws([] { Tensor bad({2, -1}); }));
}

void test_linalg() {
    constexpr int64_t kM = 7;
    constexpr int64_t kK = 19;
    constexpr int64_t kN = 13;
    // Fixed seed keeps the test reproducible.
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c)
    std::mt19937 generator(19);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    std::vector<float> a(static_cast<size_t>(kM * kK));
    std::vector<float> b(static_cast<size_t>(kK * kN));
    std::vector<float> x(static_cast<size_t>(kK));
    std::vector<float> bias(static_cast<size_t>(kM));
    for (float& value : a)
        value = distribution(generator);
    for (float& value : b)
        value = distribution(generator);
    for (float& value : x)
        value = distribution(generator);
    for (float& value : bias)
        value = distribution(generator);

    std::vector<float> c(static_cast<size_t>(kM * kN), 0.0f);
    gemm_f32(a.data(), b.data(), c.data(), kM, kN, kK);
    for (int64_t i = 0; i < kM; ++i) {
        for (int64_t j = 0; j < kN; ++j) {
            float expected = 0.0f;
            for (int64_t p = 0; p < kK; ++p) {
                expected += a[static_cast<size_t>(i * kK + p)] *
                            b[static_cast<size_t>(p * kN + j)];
            }
            CHECK_NEAR(c[static_cast<size_t>(i * kN + j)], expected, 1e-4);
        }
    }

    std::vector<float> y(static_cast<size_t>(kM));
    gemv_f32(a.data(), x.data(), bias.data(), y.data(), kM, kK);
    for (int64_t i = 0; i < kM; ++i) {
        float expected = bias[static_cast<size_t>(i)];
        for (int64_t p = 0; p < kK; ++p) {
            expected +=
                a[static_cast<size_t>(i * kK + p)] * x[static_cast<size_t>(p)];
        }
        CHECK_NEAR(y[static_cast<size_t>(i)], expected, 1e-4);
    }
}

void test_safetensors() {
    const std::filesystem::path path = temp_path("tiny.safetensors");
    const std::string header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[2,3],"
                               "\"data_offsets\":[0,24]}}";
    std::vector<uint8_t> bytes(8 + header.size() + 6 * sizeof(float), 0);
    write_le_u64(bytes.data(), header.size());
    std::memcpy(bytes.data() + 8, header.data(), header.size());
    const std::vector<float> values = {1, 2, 3, -4, -5, -6};
    std::memcpy(bytes.data() + 8 + header.size(), values.data(),
                values.size() * sizeof(float));
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    const SafetensorsFile file = SafetensorsFile::load(path);
    CHECK(file.contains("a"));
    const SafetensorInfo* info = file.find("a");
    CHECK(info != nullptr);
    // CHECK throws, so cppcheck cannot infer this is guarded.
    // cppcheck-suppress nullPointerRedundantCheck
    CHECK(info->shape == Shape({2, 3}));
    const std::vector<float> loaded = file.read_f32("a");
    for (size_t i = 0; i < values.size(); ++i) {
        CHECK_NEAR(loaded[i], values[i], 1e-9);
    }
    std::filesystem::remove(path);
}

void test_quantization() {
    // Fixed seed keeps the test reproducible.
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c)
    std::mt19937 generator(7);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    constexpr int64_t kRows = 3;
    constexpr int64_t kCols = 40;
    constexpr int64_t kM = 2;
    std::vector<float> x(static_cast<size_t>(kM * kCols));
    std::vector<float> w(static_cast<size_t>(kRows * kCols));
    for (float& value : x) {
        value = distribution(generator);
    }
    for (float& value : w) {
        value = distribution(generator);
    }
    Tensor input = Tensor::from_data({kM, kCols}, x);
    for (int64_t block : {int64_t{32}, int64_t{128}}) {
        QuantizedRows qw = quantize_q8(w.data(), kRows, kCols, block);
        QuantizedActivation qa =
            quantize_activation(x.data(), kM, kCols, block);
        QuantizedMatrix matrix;
        matrix.rows = kRows;
        matrix.cols = kCols;
        matrix.data = qw.data.data();
        matrix.scales = qw.scales.data();
        matrix.block = block;

        Tensor result = matmul_q8(input, matrix);
        std::vector<float> scalar(static_cast<size_t>(kM * kRows));
        matmul_q8_scalar(qa.data.data(), qa.scales.data(), qw.data.data(),
                         qw.scales.data(), kM, kRows, kCols, block,
                         scalar.data());
        for (int64_t i = 0; i < kM * kRows; ++i) {
            CHECK_NEAR(result.data()[i], scalar[static_cast<size_t>(i)], 1e-5);
        }
        Tensor result_tn = matmul_q8_tn(input, matrix);
        CHECK(result_tn.shape() == Shape({kRows, kM}));
        for (int64_t i = 0; i < kM; ++i) {
            for (int64_t j = 0; j < kRows; ++j) {
                CHECK_NEAR(result_tn.data()[j * kM + i],
                           scalar[static_cast<size_t>(i * kRows + j)], 1e-5);
            }
        }

        std::vector<float> dequant(static_cast<size_t>(kRows * kCols));
        dequantize_q8(qw, kRows, kCols, dequant.data(), block);
        for (int64_t r = 0; r < kRows; ++r) {
            for (int64_t c = 0; c < kCols; ++c) {
                const int64_t idx = r * kCols + c;
                CHECK_NEAR(dequant[static_cast<size_t>(idx)],
                           w[static_cast<size_t>(idx)], 0.03);
            }
        }
    }
}

void test_weight_file() {
    // Fixed seed keeps the test reproducible.
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c)
    std::mt19937 generator(11);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    constexpr int64_t kRows = 4;
    constexpr int64_t kCols = 36;
    std::vector<float> matrix(static_cast<size_t>(kRows * kCols));
    std::vector<float> vector = {1.0f, -2.0f, 3.5f};
    for (float& value : matrix) {
        value = distribution(generator);
    }
    const std::filesystem::path path = temp_path("weights.audw");
    WeightWriter writer;
    writer.add_f32("test.vector", {3}, vector.data());
    writer.add_q8("test.matrix", kRows, kCols, matrix.data());
    writer.add_q8("test.matrix32", kRows, kCols, matrix.data(), 32);
    writer.save(path);

    WeightFile file = WeightFile::load(path);
    CHECK(file.tensors().size() == 3);
    CHECK(file.contains("test.vector"));
    Tensor loaded = file.f32("test.vector");
    CHECK(loaded.shape() == Shape({3}));
    for (size_t i = 0; i < vector.size(); ++i) {
        CHECK_NEAR(loaded.data()[i], vector[i], 1e-9);
    }
    QuantizedMatrix q = file.q8("test.matrix");
    CHECK(q.rows == kRows && q.cols == kCols && q.valid());
    const QuantizedRows expected_q = quantize_q8(matrix.data(), kRows, kCols);
    CHECK(std::memcmp(q.data, expected_q.data.data(),
                      static_cast<size_t>(kRows * kCols)) == 0);
    CHECK(std::memcmp(q.scales, expected_q.scales.data(),
                      expected_q.scales.size() * sizeof(float)) == 0);
    QuantizedMatrix q32 = file.q8("test.matrix32");
    CHECK(q32.block == 32);
    CHECK(q32.blocks_per_row() == 2);
    CHECK(throws([&] { file.f32("test.matrix"); }));
    const std::uintptr_t mapped_address =
        reinterpret_cast<std::uintptr_t>(file.mapping()->data());
    const std::uintptr_t tensor_address =
        reinterpret_cast<std::uintptr_t>(loaded.data());
    CHECK(tensor_address >= mapped_address &&
          tensor_address < mapped_address + file.mapping()->size());

    WeightFile scoped = WeightFile::load(path);
    Tensor keep_alive;
    {
        WeightFile local = std::move(scoped);
        keep_alive = local.f32("test.vector");
    }
    CHECK_NEAR(keep_alive.data()[1], -2.0f, 1e-9);
    std::filesystem::remove(path);
}

void test_wav() {
    const std::filesystem::path pcm_path = temp_path("pcm.wav");
    const std::filesystem::path float_path = temp_path("float.wav");
    constexpr int kFrames = 200;
    constexpr int kChannels = 2;
    std::vector<float> samples(static_cast<size_t>(kFrames * kChannels));
    for (int i = 0; i < kFrames; ++i) {
        samples[static_cast<size_t>(i) * static_cast<size_t>(kChannels)] =
            0.5f * std::sin(2.0f * 3.1415926f * 440.0f * static_cast<float>(i) /
                            16000.0f);
        samples[static_cast<size_t>(i) * static_cast<size_t>(kChannels) + 1U] =
            -0.25f;
    }
    write_wav_pcm16(pcm_path, samples, 16000, kChannels);
    AudioClip pcm = read_wav(pcm_path);
    CHECK(pcm.sample_rate == 16000 && pcm.channels == kChannels);
    CHECK(pcm.frames() == kFrames);
    for (size_t i = 0; i < samples.size(); ++i) {
        CHECK_NEAR(pcm.samples[i], samples[i], 4e-5);
    }
    const std::vector<float> downmix = read_wav_mono(pcm_path, 16000);
    CHECK(downmix.size() == static_cast<size_t>(kFrames));
    for (int i = 0; i < kFrames; ++i) {
        const float expected =
            0.5f *
            (samples[static_cast<size_t>(i) * static_cast<size_t>(kChannels)] +
             samples[static_cast<size_t>(i) * static_cast<size_t>(kChannels) +
                     1U]);
        CHECK_NEAR(downmix[static_cast<size_t>(i)], expected, 4e-5);
    }
    std::vector<float> mono(static_cast<size_t>(kFrames));
    for (int i = 0; i < kFrames; ++i) {
        mono[static_cast<size_t>(i)] =
            samples[static_cast<size_t>(i) * static_cast<size_t>(kChannels)];
    }
    write_wav_f32(float_path, mono, 22050, 1);
    AudioClip f32 = read_wav(float_path);
    CHECK(f32.sample_rate == 22050 && f32.channels == 1);
    CHECK(f32.frames() == kFrames);
    for (int i = 0; i < kFrames; ++i) {
        CHECK_NEAR(f32.samples[static_cast<size_t>(i)],
                   mono[static_cast<size_t>(i)], 1e-7);
    }
    const std::vector<float> resampled = read_wav_mono(float_path, 16000);
    CHECK(resampled.size() >= 144 && resampled.size() <= 146);
    std::filesystem::remove(pcm_path);
    std::filesystem::remove(float_path);
}

void test_resample() {
    std::vector<float> constant(160, 0.25f);
    std::vector<float> resampled = resample_sinc(constant, 16000, 8000, 1);
    CHECK(resampled.size() == 80);
    for (float value : resampled) {
        CHECK_NEAR(value, 0.25f, 1e-5);
    }
    std::vector<float> stereo(size_t{320} * 2U, 0.5f);
    std::vector<float> stereo_out = resample_sinc(stereo, 16000, 24000, 2);
    CHECK(stereo_out.size() == size_t{480} * 2U);
}

void run(const char* name, void (*test)()) {
    try {
        test();
    } catch (const std::exception& error) {
        std::cerr << "test " << name << " threw: " << error.what() << "\n";
        ++g_failures;
    }
}

}  // namespace

int main() {
    run("tensor", test_tensor);
    run("linalg", test_linalg);
    run("safetensors", test_safetensors);
    run("quantization", test_quantization);
    run("weight_file", test_weight_file);
    run("wav", test_wav);
    run("resample", test_resample);
    std::cout << "avx512: " << (cpu_has_avx512() ? "yes" : "no") << "\n"
              << "avxvnni: " << (cpu_has_avxvnni() ? "yes" : "no") << "\n"
              << "avx2: " << (cpu_has_avx2() ? "yes" : "no") << "\n";
    if (g_failures != 0) {
        std::cerr << g_failures << " test(s) failed\n";
        return 1;
    }
    std::cout << "all tests passed\n";
    return 0;
}
