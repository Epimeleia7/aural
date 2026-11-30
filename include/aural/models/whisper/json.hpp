#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace aural::whisper {

// Small, dependency-free JSON reader for Whisper's config/tokenizer files.
class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Json> array;
    std::vector<std::pair<std::string, Json>> object;

    bool is_object() const { return type == Type::Object; }
    bool is_array() const { return type == Type::Array; }
    bool is_number() const { return type == Type::Number; }

    const Json* find(const std::string& key) const;
    const Json& at(const std::string& key) const;

    int64_t as_int(int64_t fallback = 0) const;
    bool as_bool(bool fallback = false) const;
    const std::string& as_string() const;

    static Json parse(const std::string& text);
    static Json parse_file(const std::string& path);
};

std::string read_text_file(const std::string& path);

}  // namespace aural::whisper
