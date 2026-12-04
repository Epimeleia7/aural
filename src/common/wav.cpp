#include "aural/common/wav.hpp"

#include "aural/common/base.hpp"
#include "aural/common/resample.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace aural {

namespace {

uint16_t get_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | static_cast<uint16_t>(p[1] << 8);
}

uint32_t get_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

void put_u16(std::vector<uint8_t>& out, size_t offset, uint16_t v) {
    out[offset + 0] = static_cast<uint8_t>(v);
    out[offset + 1] = static_cast<uint8_t>(v >> 8);
}

void put_u32(std::vector<uint8_t>& out, size_t offset, uint32_t v) {
    out[offset + 0] = static_cast<uint8_t>(v);
    out[offset + 1] = static_cast<uint8_t>(v >> 8);
    out[offset + 2] = static_cast<uint8_t>(v >> 16);
    out[offset + 3] = static_cast<uint8_t>(v >> 24);
}

std::vector<uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open WAV file: " + path.string());
    }
    in.seekg(0, std::ios::end);
    const std::streamoff length = in.tellg();
    if (length < 0) {
        throw std::runtime_error("cannot determine WAV file size: " +
                                 path.string());
    }
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(static_cast<size_t>(length));
    if (!data.empty()) {
        in.read(reinterpret_cast<char*>(data.data()),
                static_cast<std::streamsize>(data.size()));
        if (!in) {
            throw std::runtime_error("cannot read WAV file: " + path.string());
        }
    }
    return data;
}

void write_file(const std::filesystem::path& path,
                const std::vector<uint8_t>& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot create WAV file: " + path.string());
    }
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw std::runtime_error("cannot write WAV file: " + path.string());
    }
}

void validate_audio(const std::vector<float>& samples, int sample_rate,
                    int channels) {
    require(sample_rate > 0, "WAV sample rate must be positive");
    require(channels > 0, "WAV channel count must be positive");
    require(samples.size() % static_cast<size_t>(channels) == 0,
            "interleaved sample count is not divisible by channel count");
}

void write_wav_common(const std::filesystem::path& path,
                      const std::vector<float>& interleaved, int sample_rate,
                      int channels, bool float_samples) {
    validate_audio(interleaved, sample_rate, channels);
    const uint16_t bits = float_samples ? 32 : 16;
    const uint16_t block_align = static_cast<uint16_t>(channels * bits / 8);
    const uint64_t frame_count =
        interleaved.size() / static_cast<size_t>(channels);
    const uint64_t data_bytes =
        interleaved.size() * static_cast<size_t>(bits / 8);
    require(data_bytes <= UINT32_MAX, "WAV payload is too large");
    require(frame_count <= UINT32_MAX, "WAV frame count is too large");
    const uint64_t riff_size = 36 + data_bytes;
    require(riff_size <= UINT32_MAX, "WAV file is too large");

    std::vector<uint8_t> out(static_cast<size_t>(44 + data_bytes), 0);
    std::memcpy(out.data(), "RIFF", 4);
    put_u32(out, 4, static_cast<uint32_t>(riff_size));
    std::memcpy(out.data() + 8, "WAVE", 4);
    std::memcpy(out.data() + 12, "fmt ", 4);
    put_u32(out, 16, 16);
    put_u16(out, 20, float_samples ? 3 : 1);
    put_u16(out, 22, static_cast<uint16_t>(channels));
    put_u32(out, 24, static_cast<uint32_t>(sample_rate));
    put_u32(out, 28, static_cast<uint32_t>(sample_rate) * block_align);
    put_u16(out, 32, block_align);
    put_u16(out, 34, bits);
    std::memcpy(out.data() + 36, "data", 4);
    put_u32(out, 40, static_cast<uint32_t>(data_bytes));

    uint8_t* dst = out.data() + 44;
    if (float_samples) {
        std::memcpy(dst, interleaved.data(),
                    interleaved.size() * sizeof(float));
    } else {
        for (size_t i = 0; i < interleaved.size(); ++i) {
            const float x = interleaved[i];
            const long q = std::lrint(
                static_cast<double>(clampf(x, -1.0f, 1.0f) * 32767.0f));
            const auto value = static_cast<int16_t>(
                std::max<long>(-32768, std::min<long>(32767, q)));
            const auto u = static_cast<uint16_t>(value);
            dst[i * 2 + 0] = static_cast<uint8_t>(u);
            dst[i * 2 + 1] = static_cast<uint8_t>(u >> 8);
        }
    }
    write_file(path, out);
}

}  // namespace

AudioClip read_wav(const std::filesystem::path& path) {
    const std::vector<uint8_t> file = read_file(path);
    require(file.size() >= 12, "WAV file is too short");
    require(std::memcmp(file.data(), "RIFF", 4) == 0 &&
                std::memcmp(file.data() + 8, "WAVE", 4) == 0,
            "not a RIFF/WAVE file");
    const uint32_t riff_size = get_u32(file.data() + 4);
    require(static_cast<uint64_t>(riff_size) + 8 <= file.size(),
            "truncated WAV RIFF chunk");

    bool have_fmt = false;
    bool have_data = false;
    uint16_t format_tag = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t block_align = 0;
    uint16_t bits = 0;
    std::vector<std::pair<size_t, size_t>> data_chunks;

    size_t offset = 12;
    while (offset + 8 <= file.size()) {
        const uint8_t* chunk = file.data() + offset;
        const uint32_t chunk_size = get_u32(chunk + 4);
        const size_t payload = offset + 8;
        require(static_cast<uint64_t>(payload) + chunk_size <= file.size(),
                "truncated WAV chunk");
        if (std::memcmp(chunk, "fmt ", 4) == 0) {
            require(chunk_size >= 16, "WAV fmt chunk is too small");
            uint16_t tag = get_u16(file.data() + payload);
            if (tag == 0xfffe) {
                require(chunk_size >= 40,
                        "WAV extensible fmt chunk is too small");
                tag = get_u16(file.data() + payload + 24);
            }
            require(tag == 1 || tag == 3, "unsupported WAV sample format");
            const uint16_t ch = get_u16(file.data() + payload + 2);
            const uint32_t rate = get_u32(file.data() + payload + 4);
            const uint16_t align = get_u16(file.data() + payload + 12);
            const uint16_t bps = get_u16(file.data() + payload + 14);
            require(ch > 0 && rate > 0 && align > 0, "invalid WAV fmt values");
            require(align == static_cast<uint16_t>(ch * bps / 8),
                    "inconsistent WAV block alignment");
            if (have_fmt) {
                require(tag == format_tag && ch == channels &&
                            rate == sample_rate && align == block_align &&
                            bps == bits,
                        "multiple inconsistent WAV fmt chunks");
            }
            format_tag = tag;
            channels = ch;
            sample_rate = rate;
            block_align = align;
            bits = bps;
            have_fmt = true;
        } else if (std::memcmp(chunk, "data", 4) == 0) {
            data_chunks.emplace_back(payload, static_cast<size_t>(chunk_size));
            have_data = true;
        }
        offset = payload + chunk_size + (chunk_size & 1u);
    }
    require(have_fmt, "WAV file has no fmt chunk");
    require(have_data, "WAV file has no data chunk");
    const bool is_float = format_tag == 3;
    if (is_float) {
        require(bits == 32, "only 32-bit float WAV is supported");
    } else {
        require(bits == 8 || bits == 16 || bits == 24 || bits == 32,
                "unsupported PCM bit depth");
    }

    AudioClip clip;
    clip.sample_rate = static_cast<int>(sample_rate);
    clip.channels = static_cast<int>(channels);
    for (const auto& chunk : data_chunks) {
        require(chunk.second % block_align == 0,
                "WAV data chunk is not frame aligned");
        const size_t count = chunk.second / (bits / 8);
        const size_t old_size = clip.samples.size();
        clip.samples.resize(old_size + count);
        const uint8_t* src = file.data() + chunk.first;
        for (size_t i = 0; i < count; ++i) {
            float value = 0.0f;
            if (is_float) {
                uint32_t raw = get_u32(src + i * 4);
                std::memcpy(&value, &raw, sizeof(value));
            } else if (bits == 8) {
                value = (static_cast<int>(src[i]) - 128) / 128.0f;
            } else if (bits == 16) {
                const auto raw = static_cast<int16_t>(get_u16(src + i * 2));
                value = static_cast<float>(raw) / 32768.0f;
            } else if (bits == 24) {
                const uint8_t* p = src + i * 3;
                int32_t raw = static_cast<int32_t>(p[0]) |
                              (static_cast<int32_t>(p[1]) << 8) |
                              (static_cast<int32_t>(p[2]) << 16);
                if ((raw & 0x800000) != 0) {
                    raw |= ~0xffffff;
                }
                value = static_cast<float>(raw) / 8388608.0f;
            } else {
                const auto raw = static_cast<int32_t>(get_u32(src + i * 4));
                value =
                    static_cast<float>(static_cast<double>(raw) / 2147483648.0);
            }
            clip.samples[old_size + i] = value;
        }
    }
    return clip;
}

std::vector<float> read_wav_mono(const std::filesystem::path& path,
                                 int sample_rate) {
    require(sample_rate > 0, "target sample rate must be positive");
    const AudioClip clip = read_wav(path);
    require(!clip.samples.empty(), "audio file is empty: " + path.string());
    require(clip.channels > 0, "audio has no channels: " + path.string());

    std::vector<float> mono(static_cast<size_t>(clip.frames()), 0.0f);
    for (int64_t frame = 0; frame < clip.frames(); ++frame) {
        float sum = 0.0f;
        for (int channel = 0; channel < clip.channels; ++channel) {
            sum += clip.samples[static_cast<size_t>(frame * clip.channels +
                                                    channel)];
        }
        mono[static_cast<size_t>(frame)] =
            sum / static_cast<float>(clip.channels);
    }
    if (clip.sample_rate != sample_rate) {
        mono = resample_sinc(mono, clip.sample_rate, sample_rate, 1);
    }
    return mono;
}

void write_wav_pcm16(const std::filesystem::path& path,
                     const std::vector<float>& interleaved, int sample_rate,
                     int channels) {
    write_wav_common(path, interleaved, sample_rate, channels, false);
}

void write_wav_f32(const std::filesystem::path& path,
                   const std::vector<float>& interleaved, int sample_rate,
                   int channels) {
    write_wav_common(path, interleaved, sample_rate, channels, true);
}

}  // namespace aural
