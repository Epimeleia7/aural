#pragma once

#include <filesystem>

namespace aural::whisper {

// Converts <model_dir>/model.safetensors into <model_dir>/model.audw (or
// `output` when non-empty). F32 linear matrices are optionally quantized to Q8.
int convert_model(const std::filesystem::path& model_dir,
                  const std::filesystem::path& output, bool use_q8);

}  // namespace aural::whisper
