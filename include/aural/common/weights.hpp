#pragma once

#include "aural/common/quant.hpp"
#include "aural/common/tensor.hpp"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace aural {

enum class WeightDType : uint32_t {
    F32 = 1,
    Q8 = 2,
};

struct WeightInfo {
    std::string name;
    WeightDType dtype = WeightDType::F32;
    Shape shape;
    int64_t block = 0;
    const float* f32_data = nullptr;
    const int8_t* q8_data = nullptr;
    const float* q8_scales = nullptr;
    uint64_t data_offset = 0;
    uint64_t data_bytes = 0;
    uint64_t scales_offset = 0;
    uint64_t scales_bytes = 0;
};

struct MappedFileImpl;

// Read-only memory mapping. The weight loader never copies tensor payloads.
class MappedFile {
public:
    MappedFile();
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&&) noexcept;
    MappedFile& operator=(MappedFile&&) noexcept;

    static std::shared_ptr<MappedFile> open(const std::filesystem::path& path);

    const uint8_t* data() const;
    size_t size() const;

private:
    std::shared_ptr<MappedFileImpl> impl_;
};

// aural native weight container (.audw). This is a small, explicitly
// versioned format designed for mmap and for the kernels in this repository.
class WeightFile {
public:
    WeightFile() = default;

    static WeightFile load(const std::filesystem::path& path);

    const std::vector<WeightInfo>& tensors() const { return tensors_; }
    const WeightInfo* find(const std::string& name) const;
    bool contains(const std::string& name) const {
        return find(name) != nullptr;
    }

    Tensor f32(const std::string& name) const;
    QuantizedMatrix q8(const std::string& name) const;

    const std::shared_ptr<MappedFile>& mapping() const { return mapping_; }

private:
    std::shared_ptr<MappedFile> mapping_;
    std::vector<WeightInfo> tensors_;
};

class WeightWriter {
public:
    void add_f32(const std::string& name, Shape shape, const float* values);
    void add_q8(const std::string& name, int64_t rows, int64_t cols,
                const float* values, int64_t block = kQuantBlock);
    void save(const std::filesystem::path& path) const;

    size_t size() const { return entries_.size(); }

private:
    struct Entry {
        std::string name;
        WeightDType dtype = WeightDType::F32;
        Shape shape;
        std::vector<float> f32;
        QuantizedRows q8;
        int64_t block = kQuantBlock;
    };
    std::vector<Entry> entries_;
};

}  // namespace aural
