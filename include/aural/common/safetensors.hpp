#pragma once

#include "aural/common/base.hpp"
#include "aural/common/weights.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace aural {

struct SafetensorInfo {
    std::string name;
    std::string dtype;
    Shape shape;
    uint64_t begin = 0;  // relative to the safetensors payload
    uint64_t end = 0;
    uint64_t absolute_offset = 0;
};

// Minimal, independent reader for the public safetensors container. Only F32
// tensors are accepted. The JSON header is parsed by our own small parser; no
// JSON or model-format library is linked.
class SafetensorsFile {
public:
    static SafetensorsFile load(const std::filesystem::path& path);

    const SafetensorInfo* find(const std::string& name) const;
    bool contains(const std::string& name) const {
        return find(name) != nullptr;
    }
    const std::vector<SafetensorInfo>& tensors() const { return tensors_; }

    std::vector<float> read_f32(const std::string& name) const;
    void read_f32_into(const SafetensorInfo& info, float* out) const;

    const std::shared_ptr<MappedFile>& mapping() const { return mapping_; }

private:
    std::shared_ptr<MappedFile> mapping_;
    size_t payload_offset_ = 0;
    std::vector<SafetensorInfo> tensors_;
    std::unordered_map<std::string, size_t> index_;
};

}  // namespace aural
