#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace aural {

using Shape = std::vector<int64_t>;

constexpr uint32_t kFormatVersion = 1;

inline void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

inline int64_t checked_mul(int64_t a, int64_t b) {
    require(a >= 0 && b >= 0, "negative dimension in size computation");
    if (a != 0 && b > std::numeric_limits<int64_t>::max() / a) {
        throw std::overflow_error("tensor size overflow");
    }
    return a * b;
}

inline int64_t shape_numel(const Shape& shape) {
    int64_t n = 1;
    for (int64_t d : shape) {
        require(d >= 0, "negative tensor dimension");
        n = checked_mul(n, d);
    }
    return n;
}

inline size_t align_up(size_t value, size_t alignment) {
    require(alignment != 0 && (alignment & (alignment - 1)) == 0,
            "alignment must be a power of two");
    return (value + alignment - 1) & ~(alignment - 1);
}

inline uint32_t read_le_u32(const void* p) {
    const auto* b = static_cast<const uint8_t*>(p);
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8U) |
           (static_cast<uint32_t>(b[2]) << 16U) |
           (static_cast<uint32_t>(b[3]) << 24U);
}

inline uint64_t read_le_u64(const void* p) {
    const auto* b = static_cast<const uint8_t*>(p);
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8U) | static_cast<uint64_t>(b[i]);
    }
    return v;
}

inline void write_le_u32(void* p, uint32_t v) {
    auto* b = static_cast<uint8_t*>(p);
    b[0] = static_cast<uint8_t>(v);
    b[1] = static_cast<uint8_t>(v >> 8U);
    b[2] = static_cast<uint8_t>(v >> 16U);
    b[3] = static_cast<uint8_t>(v >> 24U);
}

inline void write_le_u64(void* p, uint64_t v) {
    auto* b = static_cast<uint8_t*>(p);
    for (uint32_t i = 0; i < 8U; ++i) {
        b[i] = static_cast<uint8_t>(v >> (8U * i));
    }
}

inline float clampf(float x, float lo, float hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

}  // namespace aural
