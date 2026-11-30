#include "aural/models/whisper/whisper.hpp"

#include "aural/common/audio.hpp"
#include "aural/common/simd.hpp"
#include "aural/models/whisper/json.hpp"
#include "aural/models/whisper/mel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

namespace aural::whisper {

namespace {

// ---------------------------------------------------------------------------
// Small tensor helpers
// ---------------------------------------------------------------------------

void add_inplace(Tensor& dst, const Tensor& src) {
    require(dst.numel() == src.numel(), "tensor add shape mismatch");
    float* d = dst.data();
    const float* s = src.data();
    for (int64_t i = 0; i < dst.numel(); ++i) {
        d[i] += s[i];
    }
}

bool have_avx2() {
#if defined(AURAL_HAVE_AVX2)
    static const bool kValue = cpu_has_avx2();
    return kValue;
#else
    return false;
#endif
}

inline float fast_exp(float x) {
    if (x < -87.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return std::numeric_limits<float>::infinity();
    }
    constexpr float kLn2 = 0.69314718055994530942f;
    constexpr float kInvLn2 = 1.44269504088896340736f;
    const float n = std::floor(x * kInvLn2 + 0.5f);
    const float r = x - n * kLn2;
    // exp(r), |r| <= ln(2)/2, Taylor series through r^7.
    float p = 1.0f / 5040.0f;
    p = p * r + 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    union {
        uint32_t bits;
        float value;
    } scale;
    scale.bits = static_cast<uint32_t>(static_cast<int32_t>(n) + 127) << 23;
    return p * scale.value;
}

// Abramowitz & Stegun 7.1.26, |error| < 1.5e-7.
inline float fast_erf(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float ax = std::fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float polynomial =
        (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t -
          0.284496736f) *
             t +
         0.254829592f) *
        t;
    return sign * (1.0f - polynomial * fast_exp(-ax * ax));
}

inline float gelu(float x) {
    return 0.5f * x * (1.0f + fast_erf(x * 0.70710678118654752440f));
}

#if defined(AURAL_HAVE_AVX2)

AURAL_TARGET_AVX2
inline __m256 exp_ps(__m256 x) {
    constexpr float kLn2 = 0.69314718055994530942f;
    constexpr float kInvLn2 = 1.44269504088896340736f;
    x = _mm256_min_ps(x, _mm256_set1_ps(88.0f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-87.0f));
    const __m256 n = _mm256_floor_ps(
        _mm256_fmadd_ps(x, _mm256_set1_ps(kInvLn2), _mm256_set1_ps(0.5f)));
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(kLn2), x);
    __m256 p = _mm256_set1_ps(1.0f / 5040.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i exponent = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(exponent));
}

AURAL_TARGET_AVX2
inline float hsum_ps(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

AURAL_TARGET_AVX2
inline __m256 erf_ps(__m256 x) {
    const __m256 sign =
        _mm256_blendv_ps(_mm256_set1_ps(1.0f), _mm256_set1_ps(-1.0f),
                         _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_LT_OQ));
    const __m256 ax = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256 t = _mm256_div_ps(
        _mm256_set1_ps(1.0f),
        _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), ax, _mm256_set1_ps(1.0f)));
    __m256 p = _mm256_set1_ps(1.061405429f);
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.453152027f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.421413741f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.284496736f));
    p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.254829592f));
    p = _mm256_mul_ps(p, t);
    const __m256 exponential =
        exp_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_setzero_ps(), ax), ax));
    return _mm256_mul_ps(sign, _mm256_sub_ps(_mm256_set1_ps(1.0f),
                                             _mm256_mul_ps(p, exponential)));
}

AURAL_TARGET_AVX2
void gelu_avx2(float* data, int64_t count) {
    const __m256 inv_sqrt2 = _mm256_set1_ps(0.70710678118654752440f);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    int64_t i = 0;
    for (; i + 8 <= count; i += 8) {
        const __m256 x = _mm256_loadu_ps(data + i);
        const __m256 value = _mm256_mul_ps(
            _mm256_mul_ps(half, x),
            _mm256_add_ps(one, erf_ps(_mm256_mul_ps(x, inv_sqrt2))));
        _mm256_storeu_ps(data + i, value);
    }
    for (; i < count; ++i) {
        data[i] = gelu(data[i]);
    }
}

AURAL_TARGET_AVX2
void softmax_avx2(float* row, int64_t count, float scale, float max_scaled) {
    const __m256 scale_v = _mm256_set1_ps(scale);
    const __m256 max_v = _mm256_set1_ps(max_scaled);
    __m256 sum_v = _mm256_setzero_ps();
    int64_t j = 0;
    for (; j + 8 <= count; j += 8) {
        __m256 value = _mm256_loadu_ps(row + j);
        value = _mm256_sub_ps(_mm256_mul_ps(value, scale_v), max_v);
        value = exp_ps(value);
        _mm256_storeu_ps(row + j, value);
        sum_v = _mm256_add_ps(sum_v, value);
    }
    float sum = hsum_ps(sum_v);
    for (; j < count; ++j) {
        const float value = fast_exp(row[j] * scale - max_scaled);
        row[j] = value;
        sum += value;
    }
    const float inv = 1.0f / sum;
    const __m256 inv_v = _mm256_set1_ps(inv);
    j = 0;
    for (; j + 8 <= count; j += 8) {
        _mm256_storeu_ps(row + j,
                         _mm256_mul_ps(_mm256_loadu_ps(row + j), inv_v));
    }
    for (; j < count; ++j) {
        row[j] *= inv;
    }
}

#endif  // AURAL_HAVE_AVX2

Tensor gelu_tensor(const Tensor& x) {
    Tensor out = x.clone();
#if defined(AURAL_HAVE_AVX2)
    if (have_avx2() && out.numel() >= 8) {
        ThreadPool& pool = ThreadPool::instance();
        if (out.numel() >= 65536 && pool.workers() > 1) {
            pool.parallel_for(out.numel(), [&](int64_t begin, int64_t end) {
                gelu_avx2(out.data() + begin, end - begin);
            });
        } else {
            gelu_avx2(out.data(), out.numel());
        }
        return out;
    }
#endif
    for (int64_t i = 0; i < out.numel(); ++i) {
        out.data()[i] = gelu(out.data()[i]);
    }
    return out;
}

struct Norm {
    Tensor weight;
    Tensor bias;

    Tensor apply(const Tensor& x) const {
        require(x.rank() == 2, "layer norm needs a rank-2 tensor");
        const int64_t rows = x.size(0);
        const int64_t cols = x.size(1);
        require(weight.numel() == cols && bias.numel() == cols,
                "layer norm parameter shape mismatch");
        Tensor out(x.shape(), 0.0f);
        constexpr double kEps = 1.0e-5;
        for (int64_t r = 0; r < rows; ++r) {
            const float* src = x.data() + r * cols;
            float* dst = out.data() + r * cols;
            double mean = 0.0;
            for (int64_t i = 0; i < cols; ++i) {
                mean += static_cast<double>(src[i]);
            }
            mean /= static_cast<double>(cols);
            double variance = 0.0;
            for (int64_t i = 0; i < cols; ++i) {
                const double delta = static_cast<double>(src[i]) - mean;
                variance += delta * delta;
            }
            variance /= static_cast<double>(cols);
            const float inv =
                static_cast<float>(1.0 / std::sqrt(variance + kEps));
            for (int64_t i = 0; i < cols; ++i) {
                dst[i] = (src[i] - static_cast<float>(mean)) * inv *
                             weight.data()[i] +
                         bias.data()[i];
            }
        }
        return out;
    }
};

struct Q8Storage {
    std::vector<int8_t> data;
    std::vector<float> scales;
};

struct TokenEmbedding {
    int64_t rows = 0;
    int64_t cols = 0;
    Tensor f32;  // [rows, cols], used when not quantized
    QuantizedMatrix q8;
    std::shared_ptr<Q8Storage> q8_owner;

    bool quantized() const { return q8.data != nullptr; }

    void lookup(int64_t token, float* out) const {
        require(token >= 0 && token < rows, "invalid embedding token");
        if (!quantized()) {
            std::memcpy(out, f32.data() + token * cols,
                        static_cast<size_t>(cols) * sizeof(float));
            return;
        }
        const int64_t blocks = (cols + q8.block - 1) / q8.block;
        const int8_t* source = q8.data + token * cols;
        const float* scales = q8.scales + token * blocks;
        for (int64_t b = 0; b < blocks; ++b) {
            const int64_t begin = b * q8.block;
            const int64_t count = std::min<int64_t>(q8.block, cols - begin);
            const float scale = scales[b];
            for (int64_t i = 0; i < count; ++i) {
                out[begin + i] = static_cast<float>(source[begin + i]) * scale;
            }
        }
    }

    std::vector<float> logits(const float* x) const {
        std::vector<float> out(static_cast<size_t>(rows), 0.0f);
        if (quantized()) {
            Tensor input = Tensor::view({1, cols}, const_cast<float*>(x));
            Tensor projected = matmul_q8(input, q8);
            std::memcpy(out.data(), projected.data(),
                        static_cast<size_t>(rows) * sizeof(float));
        } else {
            gemv_f32(f32.data(), x, nullptr, out.data(), rows, cols);
        }
        return out;
    }
};

struct Linear {
    int64_t in_features = 0;
    int64_t out_features = 0;
    Tensor weight_t;  // F32 [in, out]
    QuantizedMatrix q8;
    std::shared_ptr<Q8Storage> q8_owner;
    Tensor bias;  // [out]

    bool quantized() const { return q8.data != nullptr; }

    Tensor forward(const Tensor& x) const {
        require(x.rank() == 2, "linear needs a rank-2 input");
        require(x.size(1) == in_features, "linear input dimension mismatch");
        const int64_t rows = x.size(0);
        Tensor out;
        if (quantized()) {
            out = matmul_q8(x, q8);
        } else {
            out = Tensor({rows, out_features}, 0.0f);
            gemm_f32_mt(x.data(), weight_t.data(), out.data(), rows,
                        out_features, in_features);
        }
        if (bias.numel() != 0) {
            for (int64_t r = 0; r < rows; ++r) {
                float* row = out.data() + r * out_features;
                for (int64_t i = 0; i < out_features; ++i) {
                    row[i] += bias.data()[i];
                }
            }
        }
        return out;
    }
};

struct Conv1d {
    int64_t in_channels = 0;
    int64_t out_channels = 0;
    int64_t kernel = 0;
    int64_t stride = 1;
    int64_t padding = 1;
    Tensor weight_t;  // [in * kernel, out]
    Tensor bias;

    Tensor forward(const Tensor& x) const {
        require(x.rank() == 2 && x.size(1) == in_channels,
                "conv1d input shape mismatch");
        const int64_t length = x.size(0);
        const int64_t out_length = (length + 2 * padding - kernel) / stride + 1;
        require(out_length > 0, "conv1d output is empty");
        const int64_t patch_cols = in_channels * kernel;
        Tensor patch({out_length, patch_cols}, 0.0f);
        for (int64_t t = 0; t < out_length; ++t) {
            for (int64_t c = 0; c < in_channels; ++c) {
                for (int64_t k = 0; k < kernel; ++k) {
                    const int64_t source = t * stride + k - padding;
                    const float value = (source >= 0 && source < length)
                                          ? x.data()[source * in_channels + c]
                                          : 0.0f;
                    patch.data()[t * patch_cols + c * kernel + k] = value;
                }
            }
        }
        Tensor out({out_length, out_channels}, 0.0f);
        gemm_f32_mt(patch.data(), weight_t.data(), out.data(), out_length,
                    out_channels, patch_cols);
        for (int64_t t = 0; t < out_length; ++t) {
            float* row = out.data() + t * out_channels;
            for (int64_t o = 0; o < out_channels; ++o) {
                row[o] += bias.data()[o];
            }
        }
        return out;
    }
};

// In-place softmax over count elements, with all logits multiplied by scale.
void softmax_row(float* row, int64_t count, float scale) {
    float max_value = -std::numeric_limits<float>::infinity();
    for (int64_t j = 0; j < count; ++j) {
        max_value = std::max(max_value, row[j]);
    }
    const float max_scaled = max_value * scale;
#if defined(AURAL_HAVE_AVX2)
    if (have_avx2() && count >= 8) {
        softmax_avx2(row, count, scale, max_scaled);
    } else
#endif
    {
        float sum = 0.0f;
        for (int64_t j = 0; j < count; ++j) {
            const float value = fast_exp(row[j] * scale - max_scaled);
            row[j] = value;
            sum += value;
        }
        const float inv = 1.0f / sum;
        for (int64_t j = 0; j < count; ++j) {
            row[j] *= inv;
        }
    }
}

// q: [tq, d], k/v: [tk, d]. Returns [tq, d].
Tensor multi_head_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                            int64_t heads, bool causal) {
    require(q.rank() == 2 && k.rank() == 2 && v.rank() == 2,
            "attention needs rank-2 tensors");
    const int64_t tq = q.size(0);
    const int64_t tk = k.size(0);
    const int64_t d = q.size(1);
    require(k.size(1) == d && v.size(1) == d && k.size(0) == v.size(0),
            "attention k/v shape mismatch");
    require(heads > 0 && d % heads == 0, "invalid attention head count");
    const int64_t hd = d / heads;

    Tensor out({tq, d}, 0.0f);
    std::vector<float> qh(static_cast<size_t>(tq * hd));
    std::vector<float> kh(static_cast<size_t>(tk * hd));
    std::vector<float> vh(static_cast<size_t>(tk * hd));
    std::vector<float> kht(static_cast<size_t>(hd * tk));
    std::vector<float> oh(static_cast<size_t>(tq * hd));
    Tensor scores({tq, tk}, 0.0f);
    const int64_t causal_offset = causal ? tk - tq : 0;
    require(!causal || causal_offset >= 0, "causal attention offset mismatch");
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t t = 0; t < tq; ++t) {
            std::memcpy(qh.data() + t * hd, q.data() + t * d + h * hd,
                        static_cast<size_t>(hd) * sizeof(float));
        }
        for (int64_t t = 0; t < tk; ++t) {
            std::memcpy(kh.data() + t * hd, k.data() + t * d + h * hd,
                        static_cast<size_t>(hd) * sizeof(float));
            std::memcpy(vh.data() + t * hd, v.data() + t * d + h * hd,
                        static_cast<size_t>(hd) * sizeof(float));
        }
        for (int64_t t = 0; t < tk; ++t) {
            for (int64_t j = 0; j < hd; ++j) {
                kht[static_cast<size_t>(j * tk + t)] =
                    kh[static_cast<size_t>(t * hd + j)];
            }
        }
        gemm_f32_mt(qh.data(), kht.data(), scores.data(), tq, tk, hd);

        const auto softmax_range = [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
                float* row = scores.data() + i * tk;
                const int64_t limit = causal ? causal_offset + i : tk - 1;
                softmax_row(row, limit + 1, scale);
                for (int64_t j = limit + 1; j < tk; ++j) {
                    row[j] = 0.0f;
                }
            }
        };
        ThreadPool& pool = ThreadPool::instance();
        if (tq >= 8 && tk >= 256 && pool.workers() > 1) {
            pool.parallel_for(tq, softmax_range);
        } else {
            softmax_range(0, tq);
        }

        gemm_f32_mt(scores.data(), vh.data(), oh.data(), tq, hd, tk);
        for (int64_t t = 0; t < tq; ++t) {
            std::memcpy(out.data() + t * d + h * hd, oh.data() + t * hd,
                        static_cast<size_t>(hd) * sizeof(float));
        }
    }
    return out;
}

// Cross-attention with keys already laid out as [heads, head_dim, source]
// and values as [heads, source, head_dim].
Tensor cross_attention(const Tensor& q, const Tensor& kt, const Tensor& v,
                       int64_t heads) {
    require(q.rank() == 2 && kt.rank() == 3 && v.rank() == 3,
            "cross attention shape mismatch");
    const int64_t tq = q.size(0);
    const int64_t d = q.size(1);
    const int64_t hd = d / heads;
    const int64_t source = v.size(1);
    require(kt.size(0) == heads && kt.size(1) == hd && kt.size(2) == source &&
                v.size(0) == heads && v.size(2) == hd,
            "cross attention cache shape mismatch");

    Tensor out({tq, d}, 0.0f);
    std::vector<float> qh(static_cast<size_t>(tq * hd));
    std::vector<float> oh(static_cast<size_t>(tq * hd));
    Tensor scores({tq, source}, 0.0f);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int64_t h = 0; h < heads; ++h) {
        for (int64_t t = 0; t < tq; ++t) {
            std::memcpy(qh.data() + t * hd, q.data() + t * d + h * hd,
                        static_cast<size_t>(hd) * sizeof(float));
        }
        gemm_f32(qh.data(), kt.data() + h * hd * source, scores.data(), tq,
                 source, hd);
        for (int64_t t = 0; t < tq; ++t) {
            softmax_row(scores.data() + t * source, source, scale);
        }
        gemm_f32(scores.data(), v.data() + h * source * hd, oh.data(), tq, hd,
                 source);
        for (int64_t t = 0; t < tq; ++t) {
            std::memcpy(out.data() + t * d + h * hd, oh.data() + t * hd,
                        static_cast<size_t>(hd) * sizeof(float));
        }
    }
    return out;
}

std::string trim_ascii_whitespace(std::string text) {
    const auto is_space = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    };
    size_t begin = 0;
    while (begin < text.size() &&
           is_space(static_cast<unsigned char>(text[begin]))) {
        ++begin;
    }
    size_t end = text.size();
    while (end > begin && is_space(static_cast<unsigned char>(text[end - 1]))) {
        --end;
    }
    return text.substr(begin, end - begin);
}

int argmax_allowed(const std::vector<float>& logits,
                   const std::vector<uint8_t>& suppress, int begin_id,
                   int end_id, const std::vector<uint8_t>* extra) {
    int best = -1;
    float best_value = -std::numeric_limits<float>::infinity();
    const int n = static_cast<int>(logits.size());
    begin_id = std::max(begin_id, 0);
    end_id = std::min(end_id, n);
    for (int id = begin_id; id < end_id; ++id) {
        if (!suppress.empty() && suppress[static_cast<size_t>(id)]) {
            continue;
        }
        if (extra != nullptr && (*extra)[static_cast<size_t>(id)]) {
            continue;
        }
        if (logits[static_cast<size_t>(id)] > best_value) {
            best_value = logits[static_cast<size_t>(id)];
            best = id;
        }
    }
    return best;
}

}  // namespace

struct Model::Impl {
    struct EncoderLayer {
        Norm ln1;
        Norm ln2;
        Linear q;
        Linear k;
        Linear v;
        Linear o;
        Linear fc1;
        Linear fc2;

        Tensor forward(const Tensor& x, int64_t heads) const {
            const bool profile =
                // NOLINTNEXTLINE(concurrency-mt-unsafe)
                std::getenv("AURAL_WHISPER_PROFILE") != nullptr;
            auto t0 = std::chrono::steady_clock::now();
            Tensor n = ln1.apply(x);
            auto t1 = std::chrono::steady_clock::now();
            Tensor qv = q.forward(n);
            Tensor kv = k.forward(n);
            Tensor vv = v.forward(n);
            auto t2 = std::chrono::steady_clock::now();
            Tensor attn = multi_head_attention(qv, kv, vv, heads, false);
            auto t3 = std::chrono::steady_clock::now();
            Tensor y = x.clone();
            add_inplace(y, o.forward(attn));
            auto t4 = std::chrono::steady_clock::now();

            Tensor n2 = ln2.apply(y);
            Tensor h = gelu_tensor(fc1.forward(n2));
            h = fc2.forward(h);
            add_inplace(y, h);
            auto t5 = std::chrono::steady_clock::now();
            if (profile) {
                const auto ms = [](auto a, auto b) {
                    return std::chrono::duration<double, std::milli>(b - a)
                        .count();
                };
                std::fprintf(stderr,
                             "    norm %.1f qkv %.1f attn %.1f out %.1f "
                             "mlp %.1f\n",
                             ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t3, t4),
                             ms(t4, t5));
            }
            return y;
        }
    };

    struct DecoderLayer {
        Norm ln1;
        Norm ln2;
        Norm ln3;
        Linear self_q;
        Linear self_k;
        Linear self_v;
        Linear self_o;
        Linear cross_q;
        Linear cross_k;
        Linear cross_v;
        Linear cross_o;
        Linear fc1;
        Linear fc2;
    };

    struct DecoderCache {
        std::vector<Tensor> self_k;
        std::vector<Tensor> self_v;
        std::vector<Tensor> cross_k;
        std::vector<Tensor> cross_v;
        int64_t length = 0;
    };

    struct DecodedChunk {
        std::string text;
        std::vector<int> tokens;
    };

    Config config;
    Tokenizer tokenizer;
    ModelOptions options;
    std::unique_ptr<SafetensorsFile> safetensors;
    std::unique_ptr<WeightFile> audw;

    TokenEmbedding embed_tokens;  // [vocab, d]
    Tensor decoder_pos;           // [context, d]
    Tensor encoder_pos;           // [audio context, d]
    Conv1d conv1;
    Conv1d conv2;
    Norm encoder_ln;
    Norm decoder_ln;
    std::vector<EncoderLayer> encoder_layers;
    std::vector<DecoderLayer> decoder_layers;

    bool has(const std::string& name) const {
        if (audw) {
            return audw->contains(name);
        }
        return safetensors && safetensors->contains(name);
    }

    Shape shape(const std::string& name) const {
        require(has(name), "missing weight tensor: " + name);
        if (audw) {
            return audw->find(name)->shape;
        }
        return safetensors->find(name)->shape;
    }

    bool is_q8(const std::string& name) const {
        if (!audw) {
            return false;
        }
        const WeightInfo* info = audw->find(name);
        require(info != nullptr, "missing weight tensor: " + name);
        return info->dtype == WeightDType::Q8;
    }

    const float* f32(const std::string& name) const {
        if (audw) {
            const WeightInfo* info = audw->find(name);
            require(info != nullptr, "missing weight tensor: " + name);
            require(info->dtype == WeightDType::F32,
                    "weight tensor is not F32: " + name);
            return info->f32_data;
        }
        const SafetensorInfo* info = safetensors->find(name);
        require(info != nullptr, "missing weight tensor: " + name);
        // Safetensors payload is a raw byte view; this cast is intentional.
        // cppcheck-suppress invalidPointerCast
        return reinterpret_cast<const float*>(safetensors->mapping()->data() +
                                              info->absolute_offset);
    }

    QuantizedMatrix q8(const std::string& name) const {
        require(audw != nullptr, "Q8 weights require a .audw file");
        return audw->q8(name);
    }

    Tensor tensor(const std::string& name) const {
        if (audw) {
            return audw->f32(name);
        }
        const SafetensorInfo* info = safetensors->find(name);
        require(info != nullptr, "missing weight tensor: " + name);
        return Tensor::view(
            info->shape,
            // Safetensors payload is a raw byte view; this cast is intentional.
            // cppcheck-suppress invalidPointerCast
            const_cast<float*>(reinterpret_cast<const float*>(
                safetensors->mapping()->data() + info->absolute_offset)),
            safetensors->mapping());
    }

    void load_linear(const std::string& prefix, Linear& linear) const {
        const std::string weight_name = prefix + ".weight";
        const std::string bias_name = prefix + ".bias";
        const Shape weights_shape = shape(weight_name);
        require(weights_shape.size() == 2,
                "linear weight must be rank 2: " + weight_name);
        linear.out_features = weights_shape[0];
        linear.in_features = weights_shape[1];
        require(linear.out_features > 0 && linear.in_features > 0,
                "empty linear weight: " + weight_name);

        if (has(bias_name)) {
            linear.bias = tensor(bias_name);
            require(linear.bias.numel() == linear.out_features,
                    "linear bias shape mismatch: " + bias_name);
        } else {
            linear.bias = Tensor({linear.out_features}, 0.0f);
        }

        if (is_q8(weight_name)) {
            linear.q8 = q8(weight_name);
            require(linear.q8.rows == linear.out_features &&
                        linear.q8.cols == linear.in_features,
                    "Q8 linear weight shape mismatch: " + weight_name);
            return;
        }

        const float* source = f32(weight_name);
        if (options.quantize_q8) {
            QuantizedRows rows = quantize_q8(source, linear.out_features,
                                             linear.in_features, kQuantBlock);
            auto storage = std::make_shared<Q8Storage>();
            storage->data = std::move(rows.data);
            storage->scales = std::move(rows.scales);
            linear.q8.rows = linear.out_features;
            linear.q8.cols = linear.in_features;
            linear.q8.block = kQuantBlock;
            linear.q8.data = storage->data.data();
            linear.q8.scales = storage->scales.data();
            linear.q8_owner = std::move(storage);
        } else {
            linear.weight_t =
                Tensor({linear.in_features, linear.out_features}, 0.0f);
            float* dst = linear.weight_t.data();
            for (int64_t o = 0; o < linear.out_features; ++o) {
                const float* row = source + o * linear.in_features;
                for (int64_t i = 0; i < linear.in_features; ++i) {
                    dst[i * linear.out_features + o] = row[i];
                }
            }
        }
    }

    void load_norm(const std::string& prefix, Norm& norm) const {
        norm.weight = tensor(prefix + ".weight");
        norm.bias = tensor(prefix + ".bias");
        require(norm.weight.numel() == norm.bias.numel(),
                "layer norm parameter mismatch: " + prefix);
    }

    void load_conv(const std::string& prefix, Conv1d& conv,
                   int64_t stride) const {
        const Shape weights_shape = shape(prefix + ".weight");
        require(weights_shape.size() == 3,
                "conv weight must be rank 3: " + prefix);
        conv.out_channels = weights_shape[0];
        conv.in_channels = weights_shape[1];
        conv.kernel = weights_shape[2];
        conv.stride = stride;
        conv.padding = 1;
        conv.bias = tensor(prefix + ".bias");
        require(conv.bias.numel() == conv.out_channels,
                "conv bias shape mismatch: " + prefix);

        Tensor source = tensor(prefix + ".weight");
        conv.weight_t =
            Tensor({conv.in_channels * conv.kernel, conv.out_channels}, 0.0f);
        float* dst = conv.weight_t.data();
        for (int64_t o = 0; o < conv.out_channels; ++o) {
            for (int64_t c = 0; c < conv.in_channels; ++c) {
                for (int64_t k = 0; k < conv.kernel; ++k) {
                    dst[(c * conv.kernel + k) * conv.out_channels + o] =
                        source.data()[(o * conv.in_channels + c) * conv.kernel +
                                      k];
                }
            }
        }
    }

    void load_encoder_layer(int64_t index, EncoderLayer& layer) const {
        const std::string base =
            "model.encoder.layers." + std::to_string(index);
        load_norm(base + ".self_attn_layer_norm", layer.ln1);
        load_norm(base + ".final_layer_norm", layer.ln2);
        load_linear(base + ".self_attn.q_proj", layer.q);
        load_linear(base + ".self_attn.k_proj", layer.k);
        load_linear(base + ".self_attn.v_proj", layer.v);
        load_linear(base + ".self_attn.out_proj", layer.o);
        load_linear(base + ".fc1", layer.fc1);
        load_linear(base + ".fc2", layer.fc2);
    }

    void load_decoder_layer(int64_t index, DecoderLayer& layer) const {
        const std::string base =
            "model.decoder.layers." + std::to_string(index);
        load_norm(base + ".self_attn_layer_norm", layer.ln1);
        load_norm(base + ".encoder_attn_layer_norm", layer.ln2);
        load_norm(base + ".final_layer_norm", layer.ln3);
        load_linear(base + ".self_attn.q_proj", layer.self_q);
        load_linear(base + ".self_attn.k_proj", layer.self_k);
        load_linear(base + ".self_attn.v_proj", layer.self_v);
        load_linear(base + ".self_attn.out_proj", layer.self_o);
        load_linear(base + ".encoder_attn.q_proj", layer.cross_q);
        load_linear(base + ".encoder_attn.k_proj", layer.cross_k);
        load_linear(base + ".encoder_attn.v_proj", layer.cross_v);
        load_linear(base + ".encoder_attn.out_proj", layer.cross_o);
        load_linear(base + ".fc1", layer.fc1);
        load_linear(base + ".fc2", layer.fc2);
    }

    void load_embedding(const std::string& name,
                        TokenEmbedding& embedding) const {
        const Shape weights_shape = shape(name);
        require(weights_shape.size() == 2,
                "token embedding must be rank 2: " + name);
        embedding.rows = weights_shape[0];
        embedding.cols = weights_shape[1];
        require(embedding.rows > 0 && embedding.cols > 0,
                "empty token embedding: " + name);
        if (is_q8(name)) {
            embedding.q8 = q8(name);
            require(embedding.q8.rows == embedding.rows &&
                        embedding.q8.cols == embedding.cols,
                    "Q8 token embedding shape mismatch: " + name);
            return;
        }
        if (options.quantize_q8) {
            QuantizedRows rows = quantize_q8(f32(name), embedding.rows,
                                             embedding.cols, kQuantBlock);
            auto storage = std::make_shared<Q8Storage>();
            storage->data = std::move(rows.data);
            storage->scales = std::move(rows.scales);
            embedding.q8.rows = embedding.rows;
            embedding.q8.cols = embedding.cols;
            embedding.q8.block = kQuantBlock;
            embedding.q8.data = storage->data.data();
            embedding.q8.scales = storage->scales.data();
            embedding.q8_owner = std::move(storage);
        } else {
            embedding.f32 = tensor(name);
        }
    }

    void load_weights() {
        require(config.n_mels == kMelBins,
                "only 80-mel Whisper models are supported");
        require(config.n_audio_state == config.n_text_state,
                "encoder/decoder hidden sizes must match");
        require(config.n_audio_state > 0 && config.n_text_state > 0,
                "invalid hidden size");
        require(config.n_audio_state % config.n_audio_head == 0,
                "invalid encoder head count");
        require(config.n_text_state % config.n_text_head == 0,
                "invalid decoder head count");

        load_embedding("model.decoder.embed_tokens.weight", embed_tokens);
        decoder_pos = tensor("model.decoder.embed_positions.weight");
        encoder_pos = tensor("model.encoder.embed_positions.weight");
        require(embed_tokens.rows == config.n_vocab &&
                    embed_tokens.cols == config.n_text_state,
                "token embedding shape does not match config");
        require(decoder_pos.size(0) == config.n_text_ctx &&
                    decoder_pos.size(1) == config.n_text_state,
                "decoder position embedding shape mismatch");
        require(encoder_pos.size(0) == config.n_auraltx &&
                    encoder_pos.size(1) == config.n_audio_state,
                "encoder position embedding shape mismatch");

        load_conv("model.encoder.conv1", conv1, 1);
        load_conv("model.encoder.conv2", conv2, 2);
        load_norm("model.encoder.layer_norm", encoder_ln);
        load_norm("model.decoder.layer_norm", decoder_ln);

        encoder_layers.resize(static_cast<size_t>(config.n_audio_layer));
        for (int64_t i = 0; i < config.n_audio_layer; ++i) {
            load_encoder_layer(i, encoder_layers[static_cast<size_t>(i)]);
        }
        decoder_layers.resize(static_cast<size_t>(config.n_text_layer));
        for (int64_t i = 0; i < config.n_text_layer; ++i) {
            load_decoder_layer(i, decoder_layers[static_cast<size_t>(i)]);
        }
    }

    Tensor encode(const std::vector<float>& mel) const {
        require(static_cast<int64_t>(mel.size()) ==
                    static_cast<int64_t>(kMelBins) * kMelFrames,
                "mel spectrogram has the wrong size");
        Tensor input({kMelFrames, kMelBins}, 0.0f);
        for (int64_t frame = 0; frame < kMelFrames; ++frame) {
            for (int64_t bin = 0; bin < kMelBins; ++bin) {
                input.data()[frame * kMelBins + bin] =
                    mel[static_cast<size_t>(bin * kMelFrames + frame)];
            }
        }

        auto prof0 = std::chrono::steady_clock::now();
        Tensor x = gelu_tensor(conv1.forward(input));
        auto prof1 = std::chrono::steady_clock::now();
        x = gelu_tensor(conv2.forward(x));
        auto prof2 = std::chrono::steady_clock::now();
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        if (std::getenv("AURAL_WHISPER_PROFILE") != nullptr) {
            std::fprintf(
                stderr, "  conv1 %.1f ms, conv2 %.1f ms\n",
                std::chrono::duration<double, std::milli>(prof1 - prof0)
                    .count(),
                std::chrono::duration<double, std::milli>(prof2 - prof1)
                    .count());
        }
        require(x.size(0) == config.n_auraltx &&
                    x.size(1) == config.n_audio_state,
                "encoder conv output shape mismatch");
        add_inplace(x, encoder_pos);
        for (size_t li = 0; li < encoder_layers.size(); ++li) {
            auto t0 = std::chrono::steady_clock::now();
            x = encoder_layers[li].forward(x, config.n_audio_head);
            auto t1 = std::chrono::steady_clock::now();
            // NOLINTNEXTLINE(concurrency-mt-unsafe)
            if (std::getenv("AURAL_WHISPER_PROFILE") != nullptr) {
                std::fprintf(
                    stderr, "  layer %zu %.1f ms\n", li,
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
        }
        return encoder_ln.apply(x);
    }

    DecoderCache make_cache(const Tensor& encoded) const {
        DecoderCache cache;
        cache.self_k.reserve(decoder_layers.size());
        cache.self_v.reserve(decoder_layers.size());
        cache.cross_k.reserve(decoder_layers.size());
        cache.cross_v.reserve(decoder_layers.size());
        for (const DecoderLayer& layer : decoder_layers) {
            cache.self_k.emplace_back(
                Shape{config.n_text_ctx, config.n_text_state}, 0.0f);
            cache.self_v.emplace_back(
                Shape{config.n_text_ctx, config.n_text_state}, 0.0f);
            const int64_t source = encoded.size(0);
            const int64_t d = config.n_text_state;
            const int64_t heads = config.n_text_head;
            const int64_t hd = d / heads;
            const Tensor k = layer.cross_k.forward(encoded);
            const Tensor v = layer.cross_v.forward(encoded);
            Tensor kt({heads, hd, source}, 0.0f);
            Tensor vt({heads, source, hd}, 0.0f);
            for (int64_t t = 0; t < source; ++t) {
                for (int64_t h = 0; h < heads; ++h) {
                    for (int64_t j = 0; j < hd; ++j) {
                        const float key = k.data()[t * d + h * hd + j];
                        const float value = v.data()[t * d + h * hd + j];
                        kt.data()[(h * hd + j) * source + t] = key;
                        vt.data()[(h * source + t) * hd + j] = value;
                    }
                }
            }
            cache.cross_k.push_back(std::move(kt));
            cache.cross_v.push_back(std::move(vt));
        }
        return cache;
    }

    std::vector<float> forward_token(int token, DecoderCache& cache) const {
        // NOLINTNEXTLINE(concurrency-mt-unsafe)
        const bool profile = std::getenv("AURAL_WHISPER_PROFILE") != nullptr;
        auto p0 = std::chrono::steady_clock::now();
        double self_ms = 0.0;
        double cross_ms = 0.0;
        double mlp_ms = 0.0;
        const int64_t d = config.n_text_state;
        require(cache.length < config.n_text_ctx,
                "decoder context window exhausted");
        require(token >= 0 && token < config.n_vocab,
                "invalid decoder token id");

        Tensor x({1, d}, 0.0f);
        embed_tokens.lookup(token, x.data());
        const float* position = decoder_pos.data() + cache.length * d;
        for (int64_t i = 0; i < d; ++i) {
            x.data()[i] += position[i];
        }

        for (size_t i = 0; i < decoder_layers.size(); ++i) {
            const DecoderLayer& layer = decoder_layers[i];
            const int64_t length = cache.length;
            auto t0 = std::chrono::steady_clock::now();

            Tensor n = layer.ln1.apply(x);
            Tensor q = layer.self_q.forward(n);
            Tensor k = layer.self_k.forward(n);
            Tensor v = layer.self_v.forward(n);
            std::memcpy(cache.self_k[i].data() + length * d, k.data(),
                        static_cast<size_t>(d) * sizeof(float));
            std::memcpy(cache.self_v[i].data() + length * d, v.data(),
                        static_cast<size_t>(d) * sizeof(float));
            Tensor k_view =
                Tensor::view({length + 1, d}, cache.self_k[i].data());
            Tensor v_view =
                Tensor::view({length + 1, d}, cache.self_v[i].data());
            Tensor attn = multi_head_attention(q, k_view, v_view,
                                               config.n_text_head, true);
            add_inplace(x, layer.self_o.forward(attn));
            auto t1 = std::chrono::steady_clock::now();

            n = layer.ln2.apply(x);
            q = layer.cross_q.forward(n);
            attn = cross_attention(q, cache.cross_k[i], cache.cross_v[i],
                                   config.n_text_head);
            add_inplace(x, layer.cross_o.forward(attn));
            auto t2 = std::chrono::steady_clock::now();

            n = layer.ln3.apply(x);
            Tensor h = gelu_tensor(layer.fc1.forward(n));
            add_inplace(x, layer.fc2.forward(h));
            auto t3 = std::chrono::steady_clock::now();
            if (profile) {
                const auto ms = [](auto a, auto b) {
                    return std::chrono::duration<double, std::milli>(b - a)
                        .count();
                };
                self_ms += ms(t0, t1);
                cross_ms += ms(t1, t2);
                mlp_ms += ms(t2, t3);
            }
        }
        cache.length += 1;
        auto p1 = std::chrono::steady_clock::now();

        Tensor normalized = decoder_ln.apply(x);
        std::vector<float> logits = embed_tokens.logits(normalized.data());
        if (profile) {
            const auto now = std::chrono::steady_clock::now();
            const auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                         "  token: layers %.1f ms (self %.1f, cross %.1f, "
                         "mlp %.1f), logits %.1f ms, total %.1f ms\n",
                         ms(p0, p1), self_ms, cross_ms, mlp_ms, ms(p1, now),
                         ms(p0, now));
        }
        return logits;
    }

    DecodedChunk decode(const Tensor& encoded,
                        const TranscribeOptions& transcribe_options) const {
        const int eot = tokenizer.id("<|endoftext|>");
        int sot = tokenizer.find("<|startoftranscript|>");
        if (sot < 0) {
            sot = eot + 1;
        }
        const int notimestamps = tokenizer.id("<|notimestamps|>");
        const int task_id = tokenizer.id(transcribe_options.task == "translate"
                                             ? "<|translate|>"
                                             : "<|transcribe|>");

        DecoderCache cache = make_cache(encoded);
        std::vector<int> prompt;
        prompt.push_back(sot);
        std::vector<float> logits = forward_token(sot, cache);

        if (transcribe_options.language == "auto") {
            const int translate = tokenizer.find("<|translate|>");
            int language_id = -1;
            if (translate > sot + 1) {
                std::vector<uint8_t> no_suppress;
                language_id = argmax_allowed(logits, no_suppress, sot + 1,
                                             translate, nullptr);
            }
            if (language_id < 0) {
                language_id = tokenizer.find("<|en|>");
            }
            if (language_id >= 0) {
                prompt.push_back(language_id);
                static_cast<void>(forward_token(language_id, cache));
            }
        } else {
            const int language_id =
                tokenizer.find("<|" + transcribe_options.language + "|>");
            if (language_id >= 0) {
                prompt.push_back(language_id);
                static_cast<void>(forward_token(language_id, cache));
            } else {
                require(transcribe_options.language == "en",
                        "tokenizer has no language token for " +
                            transcribe_options.language);
            }
        }
        prompt.push_back(task_id);
        static_cast<void>(forward_token(task_id, cache));
        prompt.push_back(notimestamps);
        logits = forward_token(notimestamps, cache);

        std::vector<uint8_t> suppress(static_cast<size_t>(config.n_vocab), 0);
        for (int id : config.suppress_tokens) {
            if (id >= 0 && id < config.n_vocab) {
                suppress[static_cast<size_t>(id)] = 1;
            }
        }
        // Text-only output: never emit specials or timestamp tokens.
        for (int id = eot + 1; id < config.n_vocab; ++id) {
            suppress[static_cast<size_t>(id)] = 1;
        }
        std::vector<uint8_t> begin_suppress(static_cast<size_t>(config.n_vocab),
                                            0);
        for (int id : config.begin_suppress_tokens) {
            if (id >= 0 && id < config.n_vocab) {
                begin_suppress[static_cast<size_t>(id)] = 1;
            }
        }

        std::vector<int> tokens;
        int token = argmax_allowed(logits, suppress, 0, config.n_vocab,
                                   &begin_suppress);
        require(token >= 0, "decoder produced no valid token");
        const int limit =
            std::min(transcribe_options.max_tokens, config.n_text_ctx - 1);
        while (token != eot && static_cast<int>(tokens.size()) < limit &&
               cache.length < config.n_text_ctx) {
            tokens.push_back(token);
            if (static_cast<int>(tokens.size()) >= limit) {
                break;
            }
            logits = forward_token(token, cache);
            token =
                argmax_allowed(logits, suppress, 0, config.n_vocab, nullptr);
            require(token >= 0, "decoder produced no valid token");
        }

        DecodedChunk result;
        result.tokens = std::move(tokens);
        result.text = trim_ascii_whitespace(tokenizer.decode(result.tokens));
        return result;
    }
};

Config Config::load(const std::filesystem::path& model_dir) {
    const auto config_path = model_dir / "config.json";
    require(std::filesystem::exists(config_path),
            "missing config.json in model directory: " + model_dir.string());
    const Json root = Json::parse_file(config_path.string());
    require(root.is_object(), "config.json must contain a JSON object");

    Config config;
    const auto get_int = [&](const char* key, int fallback) {
        const Json* value = root.find(key);
        return value != nullptr ? static_cast<int>(value->as_int(fallback))
                                : fallback;
    };
    config.n_mels = get_int("num_mel_bins", 80);
    config.n_auraltx = get_int("max_source_positions", 1500);
    config.n_audio_state = get_int("d_model", 512);
    config.n_audio_head = get_int("encoder_attention_heads", 8);
    config.n_audio_layer = get_int("encoder_layers", 6);
    config.n_vocab = get_int("vocab_size", 51865);
    config.n_text_ctx = get_int("max_target_positions", 448);
    config.n_text_state = config.n_audio_state;
    config.n_text_head = get_int("decoder_attention_heads", 8);
    config.n_text_layer = get_int("decoder_layers", 6);

    const auto read_int_array = [](const Json& value, std::vector<int>& out) {
        if (!value.is_array()) {
            return;
        }
        for (const Json& item : value.array) {
            if (item.is_number()) {
                out.push_back(static_cast<int>(item.as_int()));
            }
        }
    };
    if (const Json* value = root.find("suppress_tokens")) {
        read_int_array(*value, config.suppress_tokens);
    }
    if (const Json* value = root.find("begin_suppress_tokens")) {
        read_int_array(*value, config.begin_suppress_tokens);
    }

    const auto generation_path = model_dir / "generation_config.json";
    if (config.suppress_tokens.empty() &&
        std::filesystem::exists(generation_path)) {
        const Json generation = Json::parse_file(generation_path.string());
        if (const Json* value = generation.find("suppress_tokens")) {
            read_int_array(*value, config.suppress_tokens);
        }
        if (config.begin_suppress_tokens.empty()) {
            if (const Json* value = generation.find("begin_suppress_tokens")) {
                read_int_array(*value, config.begin_suppress_tokens);
            }
        }
    }
    return config;
}

Model::Model() = default;
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

Model Model::load(const std::filesystem::path& model_dir,
                  const ModelOptions& options) {
    Model model;
    model.impl_ = std::make_unique<Impl>();
    Impl& impl = *model.impl_;
    impl.options = options;
    impl.config = Config::load(model_dir);
    impl.tokenizer = Tokenizer::load_dir(model_dir);

    const auto audw_path = model_dir / "model.audw";
    const auto safetensors_path = model_dir / "model.safetensors";
    if (std::filesystem::exists(audw_path)) {
        impl.audw = std::make_unique<WeightFile>(WeightFile::load(audw_path));
    } else if (std::filesystem::exists(safetensors_path)) {
        impl.safetensors = std::make_unique<SafetensorsFile>(
            SafetensorsFile::load(safetensors_path));
    } else {
        throw std::runtime_error("no model.audw or model.safetensors in " +
                                 model_dir.string());
    }

    if (options.verbose) {
        std::fprintf(stderr, "whisper: loading %s weights from %s\n",
                     impl.audw ? "Q8/F32 .audw" : "F32 safetensors",
                     impl.audw ? audw_path.string().c_str()
                               : safetensors_path.string().c_str());
    }
    impl.load_weights();
    if (options.verbose) {
        std::fprintf(stderr,
                     "whisper: d_model=%d enc=%dl/%dh dec=%dl/%dh vocab=%d\n",
                     impl.config.n_audio_state, impl.config.n_audio_layer,
                     impl.config.n_audio_head, impl.config.n_text_layer,
                     impl.config.n_text_head, impl.config.n_vocab);
    }
    return model;
}

const Config& Model::config() const {
    require(impl_ != nullptr, "model is not loaded");
    return impl_->config;
}

const Tokenizer& Model::tokenizer() const {
    require(impl_ != nullptr, "model is not loaded");
    return impl_->tokenizer;
}

Tensor Model::encode(const std::vector<float>& mel) const {
    require(impl_ != nullptr, "model is not loaded");
    return impl_->encode(mel);
}

TranscribeResult Model::transcribe(const std::vector<float>& samples,
                                   const TranscribeOptions& options) const {
    require(impl_ != nullptr, "model is not loaded");
    TranscribeResult result;
    result.timings.audio_samples = static_cast<int64_t>(samples.size());
    if (samples.empty()) {
        return result;
    }

    const int64_t chunk_samples = kChunkSamples;
    for (int64_t begin = 0; begin < static_cast<int64_t>(samples.size());
         begin += chunk_samples) {
        const int64_t end = std::min<int64_t>(
            begin + chunk_samples, static_cast<int64_t>(samples.size()));
        std::vector<float> chunk(samples.begin() + begin,
                                 samples.begin() + end);

        auto t0 = std::chrono::steady_clock::now();
        const std::vector<float> mel = log_mel_spectrogram(chunk);
        auto t1 = std::chrono::steady_clock::now();
        const Tensor encoded = impl_->encode(mel);
        auto t2 = std::chrono::steady_clock::now();
        Impl::DecodedChunk decoded = impl_->decode(encoded, options);
        auto t3 = std::chrono::steady_clock::now();

        result.timings.mel_ms +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        result.timings.encode_ms +=
            std::chrono::duration<double, std::milli>(t2 - t1).count();
        result.timings.decode_ms +=
            std::chrono::duration<double, std::milli>(t3 - t2).count();
        result.timings.auralhunks += 1;
        result.timings.tokens += static_cast<int64_t>(decoded.tokens.size());

        if (!decoded.text.empty()) {
            if (!result.text.empty()) {
                result.text.push_back(' ');
            }
            result.text += decoded.text;
        }
        result.tokens.insert(result.tokens.end(), decoded.tokens.begin(),
                             decoded.tokens.end());
    }
    return result;
}

}  // namespace aural::whisper
