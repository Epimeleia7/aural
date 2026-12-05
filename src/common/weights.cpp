#include "aural/common/weights.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <system_error>
#include <unordered_set>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace aural {

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#else
#endif

namespace {

constexpr uint64_t kHeaderBytes = 128;
constexpr uint64_t kEntryBytes = 192;
constexpr uint64_t kNameBytes = 80;
constexpr uint32_t kEntryDType = 80;
constexpr uint32_t kEntryRank = 84;
constexpr uint64_t kEntryDims = 88;
constexpr uint64_t kEntryDataOffset = 120;
constexpr uint64_t kEntryDataBytes = 128;
constexpr uint64_t kEntryScalesOffset = 136;
constexpr uint64_t kEntryScalesBytes = 144;
constexpr uint64_t kEntryBlock = 152;
constexpr char kMagic[8] = {'A', 'U', 'D', 'W', '0', '0', '0', '1'};
constexpr uint64_t kAlignment = 64;

struct Range {
    uint64_t begin;
    uint64_t end;
};

void validate_name(const std::string& name) {
    require(!name.empty(), "weight name must not be empty");
    require(name.size() < kNameBytes, "weight name is too long (max 79 bytes)");
    require(name.find('\0') == std::string::npos, "weight name contains NUL");
}

}  // namespace

struct MappedFileImpl {
    const uint8_t* address = nullptr;
    size_t size = 0;
#if defined(_WIN32)
    HANDLE mapping = nullptr;
#else
    void* map_address = nullptr;
#endif

    ~MappedFileImpl() {
#if defined(_WIN32)
        if (address != nullptr) {
            UnmapViewOfFile(address);
        }
        if (mapping != nullptr) {
            CloseHandle(mapping);
        }
#else
        if (map_address != nullptr && size != 0) {
            munmap(map_address, size);
        }
#endif
    }
};

MappedFile::MappedFile() = default;
MappedFile::~MappedFile() = default;
MappedFile::MappedFile(MappedFile&&) noexcept = default;
MappedFile& MappedFile::operator=(MappedFile&&) noexcept = default;

std::shared_ptr<MappedFile>
MappedFile::open(const std::filesystem::path& path) {
    auto result = std::make_shared<MappedFile>();
    auto impl = std::make_shared<MappedFileImpl>();

#if defined(_WIN32)
    HANDLE file =
        CreateFileW(path.wstring().c_str(), GENERIC_READ, FILE_SHARE_READ,
                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("cannot open weight file: " + path.string());
    }
    LARGE_INTEGER file_size{};
    if (!GetFileSizeEx(file, &file_size) || file_size.QuadPart <= 0) {
        CloseHandle(file);
        throw std::runtime_error("cannot determine weight file size: " +
                                 path.string());
    }
    HANDLE mapping =
        CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);
    if (mapping == nullptr) {
        throw std::runtime_error("cannot create weight file mapping: " +
                                 path.string());
    }
    void* address = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (address == nullptr) {
        CloseHandle(mapping);
        throw std::runtime_error("cannot map weight file: " + path.string());
    }
    impl->mapping = mapping;
    impl->address = static_cast<const uint8_t*>(address);
    impl->size = static_cast<size_t>(file_size.QuadPart);
#else
    const std::string narrow = path.string();
    const int fd = ::open(narrow.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("cannot open weight file: " + narrow + ": " +
                                 std::system_category().message(errno));
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        const int saved = errno;
        ::close(fd);
        throw std::runtime_error("cannot stat weight file: " + narrow + ": " +
                                 std::system_category().message(saved));
    }
    void* address = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ,
                         MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (address == MAP_FAILED) {
        throw std::runtime_error("cannot mmap weight file: " + narrow + ": " +
                                 std::system_category().message(errno));
    }
    impl->map_address = address;
    impl->address = static_cast<const uint8_t*>(address);
    impl->size = static_cast<size_t>(st.st_size);
#endif
    result->impl_ = std::move(impl);
    return result;
}

const uint8_t* MappedFile::data() const {
    return impl_ != nullptr ? impl_->address : nullptr;
}

size_t MappedFile::size() const {
    return impl_ != nullptr ? impl_->size : 0;
}

WeightFile WeightFile::load(const std::filesystem::path& path) {
    WeightFile result;
    result.mapping_ = MappedFile::open(path);
    const uint8_t* base = result.mapping_->data();
    const size_t file_size = result.mapping_->size();

    require(file_size >= kHeaderBytes,
            "weight file is shorter than its header");
    require(std::memcmp(base, kMagic, sizeof(kMagic)) == 0,
            "not an aural .audw weight file");
    const uint32_t version = read_le_u32(base + 8);
    const uint32_t header_bytes = read_le_u32(base + 12);
    const uint64_t stored_file_size = read_le_u64(base + 16);
    const uint32_t count = read_le_u32(base + 24);
    const uint32_t entry_bytes = read_le_u32(base + 28);
    const uint64_t entries_offset = read_le_u64(base + 32);
    require(version == kFormatVersion, "unsupported .audw version");
    require(header_bytes == kHeaderBytes, "unsupported .audw header size");
    require(entry_bytes == kEntryBytes, "unsupported .audw entry size");
    require(stored_file_size == file_size,
            ".audw file size does not match header");
    require(entries_offset == kHeaderBytes, "invalid .audw entry offset");
    const uint64_t entries_end =
        entries_offset + static_cast<uint64_t>(checked_mul(
                             static_cast<int64_t>(count), kEntryBytes));
    require(entries_end <= file_size, ".audw entry table is out of bounds");

    std::unordered_set<std::string> names;
    std::vector<Range> ranges;
    result.tensors_.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* entry = base + entries_offset + i * kEntryBytes;
        const char* raw_name = reinterpret_cast<const char*>(entry);
        const void* nul = std::memchr(raw_name, '\0', kNameBytes);
        require(nul != nullptr, ".audw tensor name is not NUL terminated");
        std::string name(
            raw_name,
            static_cast<size_t>(static_cast<const char*>(nul) - raw_name));
        validate_name(name);
        require(names.insert(name).second,
                "duplicate .audw tensor name: " + name);

        const uint32_t dtype_value = read_le_u32(entry + kEntryDType);
        require(dtype_value == static_cast<uint32_t>(WeightDType::F32) ||
                    dtype_value == static_cast<uint32_t>(WeightDType::Q8),
                "unknown .audw tensor dtype");
        const uint32_t rank = read_le_u32(entry + kEntryRank);
        require(rank >= 1 && rank <= 4, "invalid .audw tensor rank");
        Shape shape;
        shape.reserve(rank);
        for (uint32_t d = 0; d < rank; ++d) {
            const uint64_t dim =
                read_le_u64(entry + kEntryDims + static_cast<size_t>(d) * 8U);
            require(dim > 0 && dim <= static_cast<uint64_t>(INT64_MAX),
                    "invalid .audw tensor dimension");
            shape.push_back(static_cast<int64_t>(dim));
        }
        const uint64_t data_offset = read_le_u64(entry + kEntryDataOffset);
        const uint64_t data_bytes = read_le_u64(entry + kEntryDataBytes);
        const uint64_t scales_offset = read_le_u64(entry + kEntryScalesOffset);
        const uint64_t scales_bytes = read_le_u64(entry + kEntryScalesBytes);
        const uint32_t block = read_le_u32(entry + kEntryBlock);
        require(data_offset % kAlignment == 0,
                "unaligned .audw tensor payload");
        require(data_offset >= entries_end, ".audw payload overlaps metadata");
        require(data_offset + data_bytes >= data_offset &&
                    data_offset + data_bytes <= file_size,
                ".audw tensor payload is out of bounds");

        WeightInfo info;
        info.name = name;
        info.dtype = static_cast<WeightDType>(dtype_value);
        info.shape = shape;
        info.block = block;
        info.data_offset = data_offset;
        info.data_bytes = data_bytes;
        info.scales_offset = scales_offset;
        info.scales_bytes = scales_bytes;

        const int64_t numel = shape_numel(shape);
        if (info.dtype == WeightDType::F32) {
            require(numel <= static_cast<int64_t>(INT64_MAX / 4) &&
                        data_bytes ==
                            static_cast<uint64_t>(numel) * sizeof(float),
                    ".audw F32 payload size mismatch");
            require(scales_bytes == 0,
                    ".audw F32 tensor has unexpected scales");
            // The weight payload is a raw byte view; this cast is intentional.
            // cppcheck-suppress invalidPointerCast
            info.f32_data = reinterpret_cast<const float*>(base + data_offset);
            ranges.push_back({data_offset, data_offset + data_bytes});
        } else {
            require(rank == 2, ".audw Q8 tensor must have rank 2");
            require(block >= 32 && block % 32 == 0,
                    ".audw Q8 block size must be a multiple of 32");
            const int64_t rows = shape[0];
            const int64_t cols = shape[1];
            const int64_t blocks_per_row = (cols + block - 1) / block;
            require(scales_offset % kAlignment == 0,
                    "unaligned .audw Q8 scales");
            require(scales_offset >= entries_end,
                    ".audw Q8 scales overlap metadata");
            require(scales_offset + scales_bytes >= scales_offset &&
                        scales_offset + scales_bytes <= file_size,
                    ".audw Q8 scales are out of bounds");
            require(data_bytes == static_cast<uint64_t>(rows) *
                                      static_cast<uint64_t>(cols),
                    ".audw Q8 payload size mismatch");
            require(scales_bytes == static_cast<uint64_t>(rows) *
                                        static_cast<uint64_t>(blocks_per_row) *
                                        sizeof(float),
                    ".audw Q8 scale size mismatch");
            info.q8_data = reinterpret_cast<const int8_t*>(base + data_offset);
            info.q8_scales =
                // cppcheck-suppress invalidPointerCast
                reinterpret_cast<const float*>(base + scales_offset);
            ranges.push_back({data_offset, data_offset + data_bytes});
            ranges.push_back({scales_offset, scales_offset + scales_bytes});
        }
        result.tensors_.push_back(std::move(info));
    }

    std::sort(ranges.begin(), ranges.end(),
              [](const Range& a, const Range& b) { return a.begin < b.begin; });
    for (size_t i = 1; i < ranges.size(); ++i) {
        require(ranges[i - 1].end <= ranges[i].begin,
                "overlapping .audw tensor payloads");
    }
    return result;
}

const WeightInfo* WeightFile::find(const std::string& name) const {
    for (const WeightInfo& info : tensors_) {
        if (info.name == name) {
            return &info;
        }
    }
    return nullptr;
}

Tensor WeightFile::f32(const std::string& name) const {
    const WeightInfo* info = find(name);
    require(info != nullptr, "weight tensor not found: " + name);
    require(info->dtype == WeightDType::F32,
            "weight tensor is not F32: " + name);
    std::shared_ptr<void> owner = mapping_;
    return Tensor::view(info->shape, const_cast<float*>(info->f32_data),
                        std::move(owner));
}

QuantizedMatrix WeightFile::q8(const std::string& name) const {
    const WeightInfo* info = find(name);
    require(info != nullptr, "weight tensor not found: " + name);
    require(info->dtype == WeightDType::Q8, "weight tensor is not Q8: " + name);
    QuantizedMatrix q;
    q.rows = info->shape[0];
    q.cols = info->shape[1];
    q.data = info->q8_data;
    q.scales = info->q8_scales;
    q.block = info->block;
    return q;
}

void WeightWriter::add_f32(const std::string& name, Shape shape,
                           const float* values) {
    validate_name(name);
    for (const Entry& entry : entries_) {
        require(entry.name != name, "duplicate weight name: " + name);
    }
    require(!shape.empty() && shape.size() <= 4,
            "F32 weight rank must be 1..4");
    const int64_t numel = shape_numel(shape);
    for (int64_t d : shape) {
        require(d > 0, "weight dimensions must be positive");
    }
    Entry entry;
    entry.name = name;
    entry.dtype = WeightDType::F32;
    entry.shape = std::move(shape);
    entry.f32.resize(static_cast<size_t>(numel));
    if (numel != 0) {
        require(values != nullptr, "null F32 weight data");
        std::memcpy(entry.f32.data(), values,
                    static_cast<size_t>(numel) * sizeof(float));
    }
    entries_.push_back(std::move(entry));
}

void WeightWriter::add_q8(const std::string& name, int64_t rows, int64_t cols,
                          const float* values, int64_t block) {
    validate_name(name);
    for (const Entry& entry : entries_) {
        require(entry.name != name, "duplicate weight name: " + name);
    }
    require(rows > 0 && cols > 0, "Q8 matrix dimensions must be positive");
    require(block >= 32 && block % 32 == 0,
            "Q8 quantization block must be a multiple of 32");
    require(values != nullptr, "null Q8 weight data");
    Entry entry;
    entry.name = name;
    entry.dtype = WeightDType::Q8;
    entry.shape = {rows, cols};
    entry.block = block;
    entry.q8 = quantize_q8(values, rows, cols, block);
    entries_.push_back(std::move(entry));
}

void WeightWriter::save(const std::filesystem::path& path) const {
    require(entries_.size() <= UINT32_MAX, "too many tensors for .audw");
    const uint64_t count = entries_.size();
    const uint64_t entries_end = kHeaderBytes + count * kEntryBytes;
    uint64_t cursor = align_up(static_cast<size_t>(entries_end), kAlignment);

    struct Layout {
        uint64_t data_offset = 0;
        uint64_t data_bytes = 0;
        uint64_t scales_offset = 0;
        uint64_t scales_bytes = 0;
    };
    std::vector<Layout> layouts(entries_.size());
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& entry = entries_[i];
        Layout& layout = layouts[i];
        layout.data_offset = cursor;
        const int64_t numel = shape_numel(entry.shape);
        layout.data_bytes = entry.dtype == WeightDType::F32
                              ? static_cast<uint64_t>(numel) * sizeof(float)
                              : static_cast<uint64_t>(numel);
        cursor = layout.data_offset + layout.data_bytes;
        if (entry.dtype == WeightDType::Q8) {
            cursor = align_up(static_cast<size_t>(cursor), kAlignment);
            layout.scales_offset = cursor;
            layout.scales_bytes =
                static_cast<uint64_t>(entry.q8.scales.size()) * sizeof(float);
            cursor += layout.scales_bytes;
        }
        cursor = align_up(static_cast<size_t>(cursor), kAlignment);
    }
    const uint64_t file_size = cursor;

    std::vector<uint8_t> header(static_cast<size_t>(kHeaderBytes), 0);
    std::memcpy(header.data(), kMagic, sizeof(kMagic));
    write_le_u32(header.data() + 8, kFormatVersion);
    write_le_u32(header.data() + 12, static_cast<uint32_t>(kHeaderBytes));
    write_le_u64(header.data() + 16, file_size);
    write_le_u32(header.data() + 24, static_cast<uint32_t>(count));
    write_le_u32(header.data() + 28, static_cast<uint32_t>(kEntryBytes));
    write_le_u64(header.data() + 32, kHeaderBytes);
    write_le_u32(header.data() + 40, 0);
    write_le_u32(header.data() + 44, static_cast<uint32_t>(kQuantBlock));

    std::vector<uint8_t> entries(static_cast<size_t>(count * kEntryBytes), 0);
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& entry = entries_[i];
        const Layout& layout = layouts[i];
        uint8_t* out = entries.data() + i * kEntryBytes;
        // Zero-initialised entry storage makes the fixed-size name field safe.
        // NOLINTNEXTLINE(bugprone-not-null-terminated-result)
        std::memcpy(out, entry.name.data(), entry.name.size());
        write_le_u32(out + kEntryDType, static_cast<uint32_t>(entry.dtype));
        write_le_u32(out + kEntryRank,
                     static_cast<uint32_t>(entry.shape.size()));
        for (size_t d = 0; d < entry.shape.size(); ++d) {
            write_le_u64(out + kEntryDims + d * 8,
                         static_cast<uint64_t>(entry.shape[d]));
        }
        write_le_u64(out + kEntryDataOffset, layout.data_offset);
        write_le_u64(out + kEntryDataBytes, layout.data_bytes);
        write_le_u64(out + kEntryScalesOffset, layout.scales_offset);
        write_le_u64(out + kEntryScalesBytes, layout.scales_bytes);
        write_le_u32(out + kEntryBlock, entry.dtype == WeightDType::Q8
                                            ? static_cast<uint32_t>(entry.block)
                                            : 0);
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot create weight file: " + path.string());
    }
    out.write(reinterpret_cast<const char*>(header.data()),
              static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(entries.data()),
              static_cast<std::streamsize>(entries.size()));
    uint64_t current = kHeaderBytes + count * kEntryBytes;
    const std::vector<uint8_t> zeros(4096, 0);
    auto pad_to = [&](uint64_t target) {
        while (current < target) {
            const uint64_t chunk =
                std::min<uint64_t>(zeros.size(), target - current);
            out.write(reinterpret_cast<const char*>(zeros.data()),
                      static_cast<std::streamsize>(chunk));
            current += chunk;
        }
    };
    for (size_t i = 0; i < entries_.size(); ++i) {
        const Entry& entry = entries_[i];
        const Layout& layout = layouts[i];
        pad_to(layout.data_offset);
        if (entry.dtype == WeightDType::F32) {
            // The weight payload is a raw byte view; this cast is intentional.
            // cppcheck-suppress invalidPointerCast
            out.write(reinterpret_cast<const char*>(entry.f32.data()),
                      static_cast<std::streamsize>(layout.data_bytes));
        } else {
            out.write(reinterpret_cast<const char*>(entry.q8.data.data()),
                      static_cast<std::streamsize>(layout.data_bytes));
        }
        current += layout.data_bytes;
        if (entry.dtype == WeightDType::Q8) {
            pad_to(layout.scales_offset);
            // The weight payload is a raw byte view; this cast is intentional.
            // cppcheck-suppress invalidPointerCast
            out.write(reinterpret_cast<const char*>(entry.q8.scales.data()),
                      static_cast<std::streamsize>(layout.scales_bytes));
            current += layout.scales_bytes;
        }
    }
    pad_to(file_size);
    out.flush();
    if (!out) {
        throw std::runtime_error("failed while writing weight file: " +
                                 path.string());
    }
}

}  // namespace aural
