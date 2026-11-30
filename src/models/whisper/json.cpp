#include "aural/models/whisper/json.hpp"

#include "aural/common/base.hpp"

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace aural::whisper {

namespace {

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7f) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
}

class Parser {
public:
    explicit Parser(const std::string& text) : text_(text) {}

    Json parse_value() {
        skip_ws();
        require(pos_ < text_.size(), "unexpected end of JSON");
        const char c = text_[pos_];
        switch (c) {
        case '{':
            return parse_object();
        case '[':
            return parse_array();
        case '"':
            return parse_string_value();
        case 't':
            expect_literal("true");
            return make_bool(true);
        case 'f':
            expect_literal("false");
            return make_bool(false);
        case 'n':
            expect_literal("null");
            return Json{};
        default:
            return parse_number();
        }
    }

    void finish() {
        skip_ws();
        require(pos_ == text_.size(), "trailing data in JSON");
    }

private:
    static Json make_bool(bool value) {
        Json out;
        out.type = Json::Type::Bool;
        out.boolean = value;
        return out;
    }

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
        require(pos_ < text_.size(), "unexpected end of JSON");
        return text_[pos_];
    }

    void expect(char c) {
        require(peek() == c, "malformed JSON");
        ++pos_;
    }

    void expect_literal(const char* literal) {
        const size_t len = std::char_traits<char>::length(literal);
        require(text_.compare(pos_, len, literal) == 0,
                "malformed JSON literal");
        pos_ += len;
    }

    static uint32_t parse_hex4(const std::string& text, size_t& pos) {
        require(pos + 4 <= text.size(), "truncated JSON unicode escape");
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char h = text[pos++];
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
        return cp;
    }

    std::string parse_string_raw() {
        expect('"');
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
                uint32_t cp = parse_hex4(text_, pos_);
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    require(pos_ + 6 <= text_.size() && text_[pos_] == '\\' &&
                                text_[pos_ + 1] == 'u',
                            "unpaired JSON surrogate");
                    pos_ += 2;
                    const uint32_t low = parse_hex4(text_, pos_);
                    require(low >= 0xdc00 && low <= 0xdfff,
                            "invalid JSON surrogate pair");
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                } else {
                    require(cp < 0xd800 || cp > 0xdfff,
                            "unpaired JSON surrogate");
                }
                append_utf8(out, cp);
                break;
            }
            default:
                throw std::runtime_error("unsupported JSON escape");
            }
        }
        throw std::runtime_error("unterminated JSON string");
    }

    Json parse_string_value() {
        Json out;
        out.type = Json::Type::String;
        out.string = parse_string_raw();
        return out;
    }

    Json parse_number() {
        skip_ws();
        require(pos_ < text_.size(), "expected JSON number");
        const char* begin = text_.c_str() + pos_;
        char* end = nullptr;
        const double value = std::strtod(begin, &end);
        require(end != begin, "malformed JSON number");
        pos_ = static_cast<size_t>(end - text_.c_str());
        Json out;
        out.type = Json::Type::Number;
        out.number = value;
        return out;
    }

    Json parse_array() {
        expect('[');
        Json out;
        out.type = Json::Type::Array;
        if (peek() == ']') {
            ++pos_;
            return out;
        }
        while (true) {
            out.array.push_back(parse_value());
            const char c = peek();
            ++pos_;
            if (c == ']') {
                return out;
            }
            require(c == ',', "malformed JSON array");
        }
    }

    Json parse_object() {
        expect('{');
        Json out;
        out.type = Json::Type::Object;
        if (peek() == '}') {
            ++pos_;
            return out;
        }
        while (true) {
            std::string key = parse_string_raw();
            expect(':');
            out.object.emplace_back(std::move(key), parse_value());
            const char c = peek();
            ++pos_;
            if (c == '}') {
                return out;
            }
            require(c == ',', "malformed JSON object");
        }
    }

    const std::string& text_;
    size_t pos_ = 0;
};

}  // namespace

const Json* Json::find(const std::string& key) const {
    for (const auto& item : object) {
        if (item.first == key) {
            return &item.second;
        }
    }
    return nullptr;
}

const Json& Json::at(const std::string& key) const {
    const Json* value = find(key);
    require(value != nullptr, "missing JSON key: " + key);
    return *value;
}

int64_t Json::as_int(int64_t fallback) const {
    return is_number() ? static_cast<int64_t>(number) : fallback;
}

bool Json::as_bool(bool fallback) const {
    return type == Type::Bool ? boolean : fallback;
}

const std::string& Json::as_string() const {
    require(type == Type::String, "JSON value is not a string");
    return string;
}

Json Json::parse(const std::string& text) {
    Parser parser(text);
    Json out = parser.parse_value();
    parser.finish();
    return out;
}

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open file: " + path);
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    if (!in.good() && !in.eof()) {
        throw std::runtime_error("failed while reading file: " + path);
    }
    return buffer.str();
}

Json Json::parse_file(const std::string& path) {
    return parse(read_text_file(path));
}

}  // namespace aural::whisper
