#pragma once

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace aural::whisper {

// GPT-2 byte-level BPE vocabulary used by Whisper. Decoding only needs the
// token table; encoding is intentionally not implemented yet because plain
// transcription never needs to tokenize user text.
class Tokenizer {
public:
    static Tokenizer load(const std::filesystem::path& vocab_json,
                          const std::filesystem::path& added_tokens_json);
    static Tokenizer load_dir(const std::filesystem::path& model_dir);

    int vocab_size() const { return static_cast<int>(id_to_token_.size()); }
    bool contains(const std::string& text) const;
    int id(const std::string& text) const;    // throws when absent
    int find(const std::string& text) const;  // -1 when absent
    const std::string& token(int index) const;

    bool is_special(int index) const;
    std::string decode(const std::vector<int>& ids) const;

private:
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> token_to_id_;
    std::vector<uint8_t> special_;
};

}  // namespace aural::whisper
