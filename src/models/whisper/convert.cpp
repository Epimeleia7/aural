#include "aural/models/whisper/convert.hpp"

#include "aural/common/audio.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace aural::whisper {

namespace {

bool is_linear_matrix(const std::string& name, const Shape& shape) {
    // Keep positional embeddings, layer norms and convolutions in F32. The
    // token embedding is quantized too: it is tied to the output projection,
    // so Q8 makes both the lookup and the (large) logits GEMV cheaper.
    return shape.size() == 2 &&
           name.find("embed_positions") == std::string::npos &&
           name.find("conv") == std::string::npos;
}

}  // namespace

int convert_model(const std::filesystem::path& model_dir,
                  const std::filesystem::path& output, bool use_q8) {
    const auto source = model_dir / "model.safetensors";
    require(std::filesystem::exists(source),
            "missing model.safetensors in " + model_dir.string());
    const auto target = output.empty() ? (model_dir / "model.audw") : output;

    const SafetensorsFile file = SafetensorsFile::load(source);
    WeightWriter writer;
    size_t q8_count = 0;
    size_t f32_count = 0;
    for (const SafetensorInfo& info : file.tensors()) {
        const std::vector<float> values = file.read_f32(info.name);
        if (use_q8 && is_linear_matrix(info.name, info.shape)) {
            writer.add_q8(info.name, info.shape[0], info.shape[1],
                          values.data(), kQuantBlock);
            ++q8_count;
        } else {
            writer.add_f32(info.name, info.shape, values.data());
            ++f32_count;
        }
    }
    writer.save(target);
    std::fprintf(stderr, "whisper: wrote %s (%zu tensors, %zu Q8, %zu F32)\n",
                 target.string().c_str(), file.tensors().size(), q8_count,
                 f32_count);
    return 0;
}

}  // namespace aural::whisper
