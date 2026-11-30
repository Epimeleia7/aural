#include "aural/models/whisper/mel.hpp"

#include "aural/common/base.hpp"
#include "aural/common/gemm_f32.hpp"
#include "aural/common/tensor.hpp"
#include "aural/common/threads.hpp"
#include "mel_filters.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace aural::whisper {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Complex {
    float re = 0.0f;
    float im = 0.0f;
};

inline Complex complex_mul(const Complex& a, const Complex& b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

// n_fft = 400 = 20 * 20. Mixed-radix Cooley-Tukey: two stages of 20-point DFTs
// plus the N=400 twiddle. This is much cheaper than a dense 400x201 DFT and,
// unlike a dense GEMM, parallelizes cleanly across mel frames.
struct FftTables {
    Complex w20[20][20];
    Complex twiddle[20][20];
    float window[kNfft];
    Tensor filters_t;  // [201, 80]

    FftTables() : filters_t({kMelFreqBins, kMelBins}, 0.0f) {
        for (int n = 0; n < 20; ++n) {
            for (int k = 0; k < 20; ++k) {
                const double angle =
                    -2.0 * kPi * static_cast<double>((n * k) % 20) / 20.0;
                w20[n][k] = {static_cast<float>(std::cos(angle)),
                             static_cast<float>(std::sin(angle))};
            }
        }
        for (int n1 = 0; n1 < 20; ++n1) {
            for (int k1 = 0; k1 < 20; ++k1) {
                const double angle =
                    -2.0 * kPi * static_cast<double>((n1 * k1) % 400) / 400.0;
                twiddle[n1][k1] = {static_cast<float>(std::cos(angle)),
                                   static_cast<float>(std::sin(angle))};
            }
        }
        for (int n = 0; n < kNfft; ++n) {
            window[n] = static_cast<float>(
                0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(n) /
                                     static_cast<double>(kNfft)));
        }
        for (int m = 0; m < kMelBins; ++m) {
            for (int k = 0; k < kMelFreqBins; ++k) {
                filters_t.data()[k * kMelBins + m] = kMelFilters[m][k];
            }
        }
    }
};

const FftTables& fft_tables() {
    static const FftTables kTables;
    return kTables;
}

int64_t reflect_index(int64_t index, int64_t size) {
    // torch.stft(center=True) pads with reflect mode: ... 2 1 0 | 0 1 2 ...
    while (index < 0 || index >= size) {
        if (index < 0) {
            index = -index;
        } else {
            index = 2 * size - 2 - index;
        }
    }
    return index;
}

void fft400_power(const float* input, const FftTables& tables, float* power) {
    Complex a[20][20];
    for (int n1 = 0; n1 < 20; ++n1) {
        for (int k1 = 0; k1 < 20; ++k1) {
            float re = 0.0f;
            float im = 0.0f;
            for (int n2 = 0; n2 < 20; ++n2) {
                const float value = input[n1 + 20 * n2];
                const Complex& w = tables.w20[n2][k1];
                re += value * w.re;
                im += value * w.im;
            }
            a[n1][k1] = {re, im};
        }
    }

    Complex b[20];
    for (int k1 = 0; k1 < 20; ++k1) {
        for (int n1 = 0; n1 < 20; ++n1) {
            b[n1] = complex_mul(a[n1][k1], tables.twiddle[n1][k1]);
        }
        const int k2_limit = (kMelFreqBins - 1 - k1) / 20;
        for (int k2 = 0; k2 <= k2_limit; ++k2) {
            float re = 0.0f;
            float im = 0.0f;
            for (int n1 = 0; n1 < 20; ++n1) {
                const Complex& w = tables.w20[n1][k2];
                re += b[n1].re * w.re - b[n1].im * w.im;
                im += b[n1].re * w.im + b[n1].im * w.re;
            }
            power[k1 + 20 * k2] = re * re + im * im;
        }
    }
}

}  // namespace

std::vector<float> log_mel_spectrogram(const std::vector<float>& samples) {
    const FftTables& tables = fft_tables();

    std::vector<float> pcm(static_cast<size_t>(kChunkSamples), 0.0f);
    const size_t copy = std::min(samples.size(), pcm.size());
    if (copy != 0) {
        std::memcpy(pcm.data(), samples.data(), copy * sizeof(float));
    }

    Tensor power({kMelFrames, kMelFreqBins}, 0.0f);
    constexpr int64_t kPad = kNfft / 2;
    ThreadPool& pool = ThreadPool::instance();
    const auto render_frames = [&](int64_t begin, int64_t end) {
        float frame[kNfft];
        for (int64_t t = begin; t < end; ++t) {
            for (int64_t n = 0; n < kNfft; ++n) {
                const int64_t source =
                    reflect_index(t * kHopLength + n - kPad, kChunkSamples);
                frame[n] = pcm[static_cast<size_t>(source)] * tables.window[n];
            }
            fft400_power(frame, tables, power.data() + t * kMelFreqBins);
        }
    };
    if (pool.workers() > 1) {
        pool.parallel_for(kMelFrames, render_frames);
    } else {
        render_frames(0, kMelFrames);
    }

    Tensor mel({kMelFrames, kMelBins}, 0.0f);
    gemm_f32_mt(power.data(), tables.filters_t.data(), mel.data(), kMelFrames,
                kMelBins, kMelFreqBins);

    float max_log = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < mel.numel(); ++i) {
        const float value = std::max(mel.data()[i], 1.0e-10f);
        const float log_value = std::log10(value);
        mel.data()[i] = log_value;
        max_log = std::max(max_log, log_value);
    }
    const float floor = max_log - 8.0f;
    std::vector<float> out(static_cast<size_t>(kMelBins * kMelFrames));
    for (int64_t t = 0; t < kMelFrames; ++t) {
        for (int64_t m = 0; m < kMelBins; ++m) {
            const float value = std::max(mel.data()[t * kMelBins + m], floor);
            out[static_cast<size_t>(m * kMelFrames + t)] =
                (value + 4.0f) / 4.0f;
        }
    }
    return out;
}

}  // namespace aural::whisper
