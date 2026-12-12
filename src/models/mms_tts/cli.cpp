#include "aural/models/mms_tts/mms_tts.hpp"

#include "aural/common/audio.hpp"
#include "aural/common/json.hpp"

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace aural::mms_tts {

namespace {

struct Arguments {
    std::map<std::string, std::string> values;
    std::set<std::string> flags;

    bool has(const std::string& key) const {
        return values.find(key) != values.end();
    }
    std::string get(const std::string& key,
                    const std::string& fallback = "") const {
        const auto it = values.find(key);
        return it == values.end() ? fallback : it->second;
    }
    bool flag(const std::string& key) const {
        return flags.find(key) != flags.end();
    }
};

Arguments parse_arguments(int argc, char** argv, int begin) {
    static const std::set<std::string> kBooleanFlags = {"--f32", "--verbose",
                                                        "--help", "-h"};
    Arguments args;
    for (int i = begin; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.size() < 2 || arg.compare(0, 2, "--") != 0) {
            if (arg == "-h") {
                args.flags.insert("--help");
            } else {
                throw std::runtime_error("unexpected argument: " + arg);
            }
            continue;
        }
        const auto equals = arg.find('=');
        if (equals != std::string::npos) {
            args.values[arg.substr(0, equals)] = arg.substr(equals + 1);
            continue;
        }
        if (kBooleanFlags.find(arg) != kBooleanFlags.end()) {
            args.flags.insert(arg);
            continue;
        }
        if (i + 1 >= argc) {
            throw std::runtime_error("missing value for " + arg);
        }
        args.values[arg] = argv[++i];
    }
    return args;
}

std::string require_value(const Arguments& args, const std::string& key) {
    if (!args.has(key)) {
        throw std::runtime_error("missing required option " + key);
    }
    return args.get(key);
}

int parse_int(const std::string& text, const std::string& name) {
    try {
        size_t used = 0;
        const int value = std::stoi(text, &used);
        if (used != text.size()) {
            throw std::runtime_error("trailing characters");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error("invalid integer for " + name + ": " + text);
    }
}

float parse_float(const std::string& text, const std::string& name) {
    try {
        size_t used = 0;
        const float value = std::stof(text, &used);
        if (used != text.size()) {
            throw std::runtime_error("trailing characters");
        }
        return value;
    } catch (const std::exception&) {
        throw std::runtime_error("invalid number for " + name + ": " + text);
    }
}

uint64_t parse_uint64(const std::string& text, const std::string& name) {
    try {
        size_t used = 0;
        const unsigned long long value = std::stoull(text, &used);
        if (used != text.size()) {
            throw std::runtime_error("trailing characters");
        }
        return static_cast<uint64_t>(value);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid integer for " + name + ": " + text);
    }
}

std::string read_text(const Arguments& args) {
    if (args.has("--text-file")) {
        return aural::read_text_file(args.get("--text-file"));
    }
    return require_value(args, "--text");
}

Options options_from_arguments(const Arguments& args) {
    Options options;
    if (args.has("--speed")) {
        options.speed = parse_float(args.get("--speed"), "--speed");
    }
    if (args.has("--noise-scale")) {
        options.noise_scale =
            parse_float(args.get("--noise-scale"), "--noise-scale");
    }
    if (args.has("--noise-scale-duration")) {
        options.noise_scale_duration = parse_float(
            args.get("--noise-scale-duration"), "--noise-scale-duration");
    }
    if (args.has("--seed")) {
        options.seed = parse_uint64(args.get("--seed"), "--seed");
    }
    options.profile = args.flag("--verbose");
    return options;
}

void print_usage() {
    std::cout
        << "aural tts - MMS-TTS (VITS) speech synthesis\n\n"
        << "usage:\n"
        << "  aural tts say     --model DIR --text TEXT --out FILE [options]\n"
        << "  aural tts tokens  --model DIR --text TEXT\n"
        << "  aural tts bench   --model DIR --text TEXT [--iterations N]\n"
        << "  aural tts info    --model DIR\n"
        << "  aural tts convert --model DIR [--out FILE]\n\n"
        << "options:\n"
        << "  --speed F                  speaking speed (default: 1.0)\n"
        << "  --noise-scale F            waveform noise (default: 0.0)\n"
        << "  --noise-scale-duration F   duration noise (default: 0.0)\n"
        << "  --seed N                   RNG seed (default: 1234)\n"
        << "  --text-file FILE           read text from a UTF-8 file\n"
        << "  --f32                      write F32 WAV instead of PCM16\n"
        << "  --iterations N             bench iterations (default: 3)\n"
        << "  --verbose                  print model and timing details\n"
        << "\n"
        << "model directory must contain config.json, vocab.json,\n"
        << "tokenizer_config.json and model.safetensors or model.audw.\n";
}

void print_timings(const Result& result) {
    const Timings& timings = result.timings;
    const double seconds =
        static_cast<double>(timings.samples) / static_cast<double>(16000);
    std::fprintf(
        stderr,
        "tts: %lld tokens, %lld frames, %.2fs audio, encoder %.1f ms, "
        "duration %.1f ms, flow %.1f ms, decoder %.1f ms, total %.1f ms\n",
        static_cast<long long>(timings.text_tokens),
        static_cast<long long>(timings.frames), seconds, timings.encoder_ms,
        timings.duration_ms, timings.flow_ms, timings.decoder_ms,
        timings.total_ms);
}

int command_say(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const auto output = require_value(args, "--out");
    const std::string text = read_text(args);
    const Model model = Model::load(model_dir, args.flag("--verbose"));
    const Result result = model.synthesize(text, options_from_arguments(args));
    if (args.flag("--f32")) {
        write_wav_f32(output, result.waveform, model.config().sample_rate, 1);
    } else {
        write_wav_pcm16(output, result.waveform, model.config().sample_rate, 1);
    }
    if (args.flag("--verbose")) {
        print_timings(result);
    }
    return 0;
}

int command_tokens(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const Model model = Model::load(model_dir, false);
    const std::vector<int> ids = model.tokenize(read_text(args));
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i != 0) {
            std::cout << " ";
        }
        std::cout << ids[i];
    }
    std::cout << "\n";
    return 0;
}

int command_bench(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const std::string text = read_text(args);
    const Model model = Model::load(model_dir, args.flag("--verbose"));
    const Options options = options_from_arguments(args);
    int iterations = 3;
    if (args.has("--iterations")) {
        iterations = parse_int(args.get("--iterations"), "--iterations");
        if (iterations < 1) {
            throw std::runtime_error("--iterations must be at least 1");
        }
    }
    double total = 0.0;
    for (int i = 0; i < iterations; ++i) {
        const Result result = model.synthesize(text, options);
        total += result.timings.total_ms;
        std::fprintf(stderr, "tts: run %d: %lld frames, %.2fs audio, %.1f ms\n",
                     i + 1, static_cast<long long>(result.timings.frames),
                     static_cast<double>(result.timings.samples) /
                         static_cast<double>(model.config().sample_rate),
                     result.timings.total_ms);
    }
    std::fprintf(stderr, "tts: average %.1f ms over %d run(s)\n",
                 total / iterations, iterations);
    return 0;
}

int command_info(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const Model model = Model::load(model_dir, false);
    const Config& config = model.config();
    std::cout << "model: " << model_dir << "\n"
              << "weights: " << config.weights << "\n"
              << "parameters: " << config.parameters << "\n"
              << "sample rate: " << config.sample_rate << "\n"
              << "hidden: " << config.hidden_size << "\n"
              << "ffn: " << config.ffn_dim << "\n"
              << "layers: " << config.num_hidden_layers << "\n"
              << "heads: " << config.num_attention_heads << "\n"
              << "flow: " << config.flow_size << "\n"
              << "vocab: " << config.vocab_size << "\n"
              << "add_blank: " << (config.add_blank ? "yes" : "no") << "\n"
              << "normalize: " << (config.normalize ? "yes" : "no") << "\n"
              << "phonemize: " << (config.phonemize ? "yes" : "no") << "\n";
    return 0;
}

int command_convert(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const auto source = std::filesystem::path(model_dir) / "model.safetensors";
    require(std::filesystem::exists(source),
            "missing model.safetensors in " + model_dir);
    const auto output = args.get("--out");
    const auto target = output.empty()
                          ? std::filesystem::path(model_dir) / "model.audw"
                          : std::filesystem::path(output);
    const SafetensorsFile file = SafetensorsFile::load(source);
    WeightWriter writer;
    for (const SafetensorInfo& info : file.tensors()) {
        const std::vector<float> values = file.read_f32(info.name);
        writer.add_f32(info.name, info.shape, values.data());
    }
    writer.save(target);
    std::fprintf(stderr, "tts: wrote %s (%zu tensors)\n",
                 target.string().c_str(), file.tensors().size());
    return 0;
}

}  // namespace

int cli_main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 1;
        }
        const std::string command = argv[1];
        if (command == "--help" || command == "-h" || command == "help") {
            print_usage();
            return 0;
        }
        const Arguments args = parse_arguments(argc, argv, 2);
        if (args.flag("--help")) {
            print_usage();
            return 0;
        }
        if (command == "say") {
            return command_say(args);
        }
        if (command == "tokens") {
            return command_tokens(args);
        }
        if (command == "bench") {
            return command_bench(args);
        }
        if (command == "info") {
            return command_info(args);
        }
        if (command == "convert") {
            return command_convert(args);
        }
        std::cerr << "tts: unknown command: " << command << "\n";
        print_usage();
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "tts: " << error.what() << "\n";
        return 1;
    }
}

}  // namespace aural::mms_tts
