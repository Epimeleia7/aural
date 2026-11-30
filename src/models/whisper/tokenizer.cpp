#include "aural/models/whisper/tokenizer.hpp"

#include "aural/common/base.hpp"
#include "aural/models/whisper/json.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>

namespace aural::whisper {

namespace {

// GPT-2 maps the 256 raw bytes onto printable Unicode code points. This is the
// inverse table: code point -> original byte.
const std::unordered_map<uint32_t, uint8_t>& byte_decoder() {
    static const std::unordered_map<uint32_t, uint8_t> kTable = [] {
        std::vector<int> bytes;
        bytes.reserve(256);
        for (int b = 33; b <= 126; ++b)
            bytes.push_back(b);
        for (int b = 161; b <= 172; ++b)
            bytes.push_back(b);
        for (int b = 174; b <= 255; ++b)
            bytes.push_back(b);
        std::vector<int> codepoints = bytes;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bytes.begin(), bytes.end(), b) == bytes.end()) {
                bytes.push_back(b);
                codepoints.push_back(256 + extra);
                ++extra;
            }
        }
        std::unordered_map<uint32_t, uint8_t> result;
        result.reserve(256);
        for (size_t i = 0; i < bytes.size(); ++i) {
            result[static_cast<uint32_t>(codepoints[i])] =
                static_cast<uint8_t>(bytes[i]);
        }
        return result;
    }();
    return kTable;
}

// Returns the byte length of the UTF-8 code point at `pos`, or 0 if invalid.
size_t utf8_decode(const std::string& text, size_t pos, uint32_t& cp) {
    const auto byte = [&](size_t i) { return static_cast<uint8_t>(text[i]); };
    const uint8_t first = byte(pos);
    if (first < 0x80) {
        cp = first;
        return 1;
    }
    if ((first & 0xe0) == 0xc0) {
        if (pos + 1 >= text.size() || (byte(pos + 1) & 0xc0) != 0x80)
            return 0;
        cp = (static_cast<uint32_t>(first & 0x1f) << 6) |
             static_cast<uint32_t>(byte(pos + 1) & 0x3f);
        return 2;
    }
    if ((first & 0xf0) == 0xe0) {
        if (pos + 2 >= text.size() || (byte(pos + 1) & 0xc0) != 0x80 ||
            (byte(pos + 2) & 0xc0) != 0x80) {
            return 0;
        }
        cp = (static_cast<uint32_t>(first & 0x0f) << 12) |
             (static_cast<uint32_t>(byte(pos + 1) & 0x3f) << 6) |
             static_cast<uint32_t>(byte(pos + 2) & 0x3f);
        return 3;
    }
    if ((first & 0xf8) == 0xf0) {
        if (pos + 3 >= text.size() || (byte(pos + 1) & 0xc0) != 0x80 ||
            (byte(pos + 2) & 0xc0) != 0x80 || (byte(pos + 3) & 0xc0) != 0x80) {
            return 0;
        }
        cp = (static_cast<uint32_t>(first & 0x07) << 18) |
             (static_cast<uint32_t>(byte(pos + 1) & 0x3f) << 12) |
             (static_cast<uint32_t>(byte(pos + 2) & 0x3f) << 6) |
             static_cast<uint32_t>(byte(pos + 3) & 0x3f);
        return 4;
    }
    return 0;
}

bool looks_special(const std::string& token) {
    return token.size() >= 4 && token.compare(0, 2, "<|") == 0 &&
           token.compare(token.size() - 2, 2, "|>") == 0;
}

void add_token(std::vector<std::string>& id_to_token,
               std::unordered_map<std::string, int>& token_to_id,
               std::vector<uint8_t>& special, const std::string& token, int id,
               bool is_special) {
    require(id >= 0, "negative token id");
    if (static_cast<size_t>(id) >= id_to_token.size()) {
        id_to_token.resize(static_cast<size_t>(id) + 1);
        special.resize(static_cast<size_t>(id) + 1, 0);
    }
    const auto existing = token_to_id.find(token);
    if (existing != token_to_id.end() && existing->second != id) {
        token_to_id.erase(existing);
    }
    id_to_token[static_cast<size_t>(id)] = token;
    token_to_id[token] = id;
    special[static_cast<size_t>(id)] = is_special ? 1 : 0;
}

}  // namespace

Tokenizer Tokenizer::load(const std::filesystem::path& vocab_json,
                          const std::filesystem::path& added_tokens_json) {
    Tokenizer result;
    const Json vocab = Json::parse_file(vocab_json.string());
    require(vocab.is_object(), "vocab.json must contain a JSON object");
    for (const auto& entry : vocab.object) {
        require(entry.second.is_number(), "vocab entry is not a number");
        const int id = static_cast<int>(entry.second.as_int());
        add_token(result.id_to_token_, result.token_to_id_, result.special_,
                  entry.first, id, looks_special(entry.first));
    }

    if (!added_tokens_json.empty() &&
        std::filesystem::exists(added_tokens_json)) {
        const Json added = Json::parse_file(added_tokens_json.string());
        require(added.is_object(),
                "added_tokens.json must contain a JSON object");
        for (const auto& entry : added.object) {
            require(entry.second.is_number(),
                    "added token entry is not a number");
            const int id = static_cast<int>(entry.second.as_int());
            add_token(result.id_to_token_, result.token_to_id_, result.special_,
                      entry.first, id, true);
        }
    }

    require(!result.id_to_token_.empty(), "empty tokenizer vocabulary");
    // Any remaining <|...|> strings in the base vocabulary are special too.
    for (size_t i = 0; i < result.id_to_token_.size(); ++i) {
        if (looks_special(result.id_to_token_[i])) {
            result.special_[i] = 1;
        }
    }
    return result;
}

Tokenizer Tokenizer::load_dir(const std::filesystem::path& model_dir) {
    const auto vocab = model_dir / "vocab.json";
    const auto added = model_dir / "added_tokens.json";
    require(std::filesystem::exists(vocab),
            "missing vocab.json in model directory: " + model_dir.string());
    return load(vocab, added);
}

bool Tokenizer::contains(const std::string& text) const {
    return token_to_id_.find(text) != token_to_id_.end();
}

int Tokenizer::id(const std::string& text) const {
    const int value = find(text);
    require(value >= 0, "token not found in vocabulary: " + text);
    return value;
}

int Tokenizer::find(const std::string& text) const {
    const auto it = token_to_id_.find(text);
    return it == token_to_id_.end() ? -1 : it->second;
}

const std::string& Tokenizer::token(int index) const {
    static const std::string kEmpty;
    if (index < 0 || static_cast<size_t>(index) >= id_to_token_.size()) {
        return kEmpty;
    }
    return id_to_token_[static_cast<size_t>(index)];
}

bool Tokenizer::is_special(int index) const {
    return index >= 0 && static_cast<size_t>(index) < special_.size() &&
           special_[static_cast<size_t>(index)] != 0;
}

std::string Tokenizer::decode(const std::vector<int>& ids) const {
    const auto& decoder = byte_decoder();
    std::string bytes;
    bytes.reserve(ids.size() * 4);
    for (int token_id : ids) {
        if (is_special(token_id)) {
            continue;
        }
        const std::string& piece = token(token_id);
        size_t pos = 0;
        while (pos < piece.size()) {
            uint32_t cp = 0;
            const size_t length = utf8_decode(piece, pos, cp);
            if (length == 0) {
                bytes.push_back(piece[pos]);
                ++pos;
                continue;
            }
            const auto it = decoder.find(cp);
            if (it != decoder.end()) {
                bytes.push_back(static_cast<char>(it->second));
            } else {
                bytes.append(piece, pos, length);
            }
            pos += length;
        }
    }
    return bytes;
}

}  // namespace aural::whisper
