#include "aural/common/safetensors.hpp"

#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace aural {

namespace {

class JsonCursor {
public:
    explicit JsonCursor(const std::string& text) : text_(text) {}

    void skip_ws() {
        while (pos_ < text_.size()) {
            const char c = text_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() {
        skip_ws();
        require(pos_ < text_.size(), "unexpected end of safetensors JSON");
        return text_[pos_];
    }

    void expect(char c) {
        require(peek() == c, "malformed safetensors JSON");
        ++pos_;
    }

    std::string parse_string() {
        skip_ws();
        require(pos_ < text_.size() && text_[pos_] == '"',
                "expected JSON string");
        ++pos_;
        std::string out;
        while (pos_ < text_.size()) {
            const char c = text_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            require(pos_ < text_.size(), "truncated JSON escape");
            const char esc = text_[pos_++];
            switch (esc) {
            case '"':
            case '\\':
            case '/':
                out.push_back(esc);
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                require(pos_ + 4 <= text_.size(),
                        "truncated JSON unicode escape");
                uint32_t cp = 0;
                for (int i = 0; i < 4; ++i) {
                    const char h = text_[pos_++];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') {
                        cp += static_cast<uint32_t>(h - '0');
                    } else if (h >= 'a' && h <= 'f') {
                        cp += static_cast<uint32_t>(h - 'a' + 10);
                    } else if (h >= 'A' && h <= 'F') {
                        cp += static_cast<uint32_t>(h - 'A' + 10);
                    } else {
                        throw std::runtime_error("invalid JSON unicode escape");
                    }
                }
                if (cp < 0x80) {
                    out.push_back(static_cast<char>(cp));
                } else if (cp < 0x800) {
                    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
                } else {
                    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
                    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
                    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
                }
                break;
            }
            default:
                throw std::runtime_error("unsupported JSON escape");
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }

    int64_t parse_int() {
        skip_ws();
        require(pos_ < text_.size(), "expected JSON integer");
        bool negative = false;
        if (text_[pos_] == '-') {
            negative = true;
            ++pos_;
        }
        require(pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9',
                "expected JSON integer");
        int64_t value = 0;
        while (pos_ < text_.size() && text_[pos_] >= '0' &&
               text_[pos_] <= '9') {
            value = value * 10 + (text_[pos_] - '0');
            ++pos_;
        }
        return negative ? -value : value;
    }

    std::vector<int64_t> parse_int_array() {
        std::vector<int64_t> result;
        expect('[');
        if (peek() == ']') {
            ++pos_;
            return result;
        }
        while (true) {
            result.push_back(parse_int());
            const char c = peek();
            ++pos_;
            if (c == ']') {
                return result;
            }
            require(c == ',', "malformed JSON integer array");
        }
    }

    void skip_value() {
        const char c = peek();
        if (c == '"') {
            (void)parse_string();
        } else if (c == '{') {
            ++pos_;
            if (peek() == '}') {
                ++pos_;
                return;
            }
            while (true) {
                (void)parse_string();
                expect(':');
                skip_value();
                const char sep = peek();
                ++pos_;
                if (sep == '}') {
                    return;
                }
                require(sep == ',', "malformed JSON object");
            }
        } else if (c == '[') {
            ++pos_;
            if (peek() == ']') {
                ++pos_;
                return;
            }
            while (true) {
                skip_value();
                const char sep = peek();
                ++pos_;
                if (sep == ']') {
                    return;
                }
                require(sep == ',', "malformed JSON array");
            }
        } else if (c == 't' || c == 'f' || c == 'n') {
            if (c == 't') {
                require(text_.compare(pos_, 4, "true") == 0,
                        "bad JSON literal");
                pos_ += 4;
            } else if (c == 'f') {
                require(text_.compare(pos_, 5, "false") == 0,
                        "bad JSON literal");
                pos_ += 5;
            } else {
                require(text_.compare(pos_, 4, "null") == 0,
                        "bad JSON literal");
                pos_ += 4;
            }
        } else {
            (void)parse_int();
        }
    }

    void finish() {
        skip_ws();
        require(pos_ == text_.size(), "trailing data in safetensors JSON");
    }

    size_t position() const { return pos_; }
    void consume_any() { ++pos_; }

private:
    const std::string& text_;
    size_t pos_ = 0;
};

SafetensorInfo parse_tensor(const std::string& name,
                            const std::string& json_text,
                            uint64_t payload_offset, uint64_t payload_size) {
    JsonCursor cursor(json_text);
    cursor.expect('{');
    SafetensorInfo info;
    info.name = name;
    bool have_dtype = false;
    bool have_shape = false;
    bool have_offsets = false;
    int64_t begin = -1;
    int64_t end = -1;
    if (cursor.peek() == '}') {
        throw std::runtime_error("empty safetensors tensor entry");
    }
    while (true) {
        const std::string key = cursor.parse_string();
        cursor.expect(':');
        if (key == "dtype") {
            info.dtype = cursor.parse_string();
            have_dtype = true;
        } else if (key == "shape") {
            const std::vector<int64_t> shape = cursor.parse_int_array();
            info.shape.assign(shape.begin(), shape.end());
            have_shape = true;
        } else if (key == "data_offsets") {
            const std::vector<int64_t> offsets = cursor.parse_int_array();
            require(offsets.size() == 2, "invalid safetensors data_offsets");
            begin = offsets[0];
            end = offsets[1];
            have_offsets = true;
        } else {
            cursor.skip_value();
        }
        const char sep = cursor.peek();
        cursor.consume_any();
        if (sep == '}') {
            break;
        }
        require(sep == ',', "malformed safetensors tensor entry");
    }
    cursor.finish();
    require(have_dtype && have_shape && have_offsets,
            "incomplete safetensors tensor entry");
    require(info.dtype == "F32",
            "only F32 safetensors are supported: " + info.name);
    require(begin >= 0 && end >= begin, "invalid safetensors data offsets");
    const uint64_t count = static_cast<uint64_t>(shape_numel(info.shape));
    require(static_cast<uint64_t>(end - begin) == count * sizeof(float),
            "safetensors tensor byte size mismatch: " + info.name);
    require(static_cast<uint64_t>(end) <= payload_size,
            "safetensors tensor data is out of bounds: " + info.name);
    info.begin = static_cast<uint64_t>(begin);
    info.end = static_cast<uint64_t>(end);
    info.absolute_offset = payload_offset + static_cast<uint64_t>(begin);
    return info;
}

}  // namespace

SafetensorsFile SafetensorsFile::load(const std::filesystem::path& path) {
    SafetensorsFile result;
    result.mapping_ = MappedFile::open(path);
    const uint8_t* base = result.mapping_->data();
    const size_t file_size = result.mapping_->size();
    require(file_size >= 8, "safetensors file is too short");
    const uint64_t header_size = read_le_u64(base);
    require(header_size <= file_size - 8,
            "safetensors header is out of bounds");
    result.payload_offset_ = 8 + static_cast<size_t>(header_size);
    const uint64_t payload_size = file_size - result.payload_offset_;
    const std::string header(reinterpret_cast<const char*>(base + 8),
                             static_cast<size_t>(header_size));

    JsonCursor cursor(header);
    cursor.expect('{');
    if (cursor.peek() == '}') {
        cursor.consume_any();
    } else {
        std::unordered_set<std::string> names;
        while (true) {
            const std::string key = cursor.parse_string();
            cursor.expect(':');
            if (key == "__metadata__") {
                cursor.skip_value();
            } else {
                require(names.insert(key).second,
                        "duplicate safetensors name: " + key);
                const size_t value_begin = cursor.position();
                cursor.skip_value();
                require(cursor.position() > value_begin,
                        "malformed safetensors value");
                const std::string value =
                    header.substr(value_begin, cursor.position() - value_begin);
                result.index_[key] = result.tensors_.size();
                result.tensors_.push_back(parse_tensor(
                    key, value, result.payload_offset_, payload_size));
            }
            const char sep = cursor.peek();
            cursor.consume_any();
            if (sep == '}') {
                break;
            }
            require(sep == ',', "malformed safetensors top-level object");
        }
    }
    cursor.finish();
    return result;
}

const SafetensorInfo* SafetensorsFile::find(const std::string& name) const {
    const auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

void SafetensorsFile::read_f32_into(const SafetensorInfo& info,
                                    float* out) const {
    require(out != nullptr, "null safetensors output buffer");
    const int64_t count = shape_numel(info.shape);
    std::memcpy(out, mapping_->data() + info.absolute_offset,
                static_cast<size_t>(count) * sizeof(float));
}

std::vector<float> SafetensorsFile::read_f32(const std::string& name) const {
    const SafetensorInfo* info = find(name);
    require(info != nullptr, "safetensors tensor not found: " + name);
    std::vector<float> out(static_cast<size_t>(shape_numel(info->shape)));
    if (!out.empty()) {
        read_f32_into(*info, out.data());
    }
    return out;
}

}  // namespace aural
