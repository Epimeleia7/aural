#include "aural/models/whisper/whisper.hpp"

#include "aural/common/audio.hpp"
#include "aural/models/whisper/convert.hpp"
#include "aural/models/whisper/mel.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace aural::whisper {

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
    static const std::set<std::string> kBooleanFlags = {"--q8", "--verbose",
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

std::vector<float> load_audio_16k_mono(const std::filesystem::path& path) {
    const AudioClip clip = read_wav(path);
    require(!clip.samples.empty(), "audio file is empty: " + path.string());
    require(clip.channels > 0, "audio has no channels: " + path.string());

    std::vector<float> mono(static_cast<size_t>(clip.frames()), 0.0f);
    for (int64_t frame = 0; frame < clip.frames(); ++frame) {
        float sum = 0.0f;
        for (int channel = 0; channel < clip.channels; ++channel) {
            sum += clip.samples[static_cast<size_t>(frame * clip.channels +
                                                    channel)];
        }
        mono[static_cast<size_t>(frame)] =
            sum / static_cast<float>(clip.channels);
    }
    if (clip.sample_rate != kSampleRate) {
        mono = resample_sinc(mono, clip.sample_rate, kSampleRate, 1);
    }
    return mono;
}

void print_usage() {
    std::cout
        << "aural whisper - Whisper speech recognition\n\n"
        << "usage:\n"
        << "  aural whisper transcribe --model DIR --audio FILE [options]\n"
        << "  aural whisper bench      --model DIR --audio FILE [options]\n"
        << "  aural whisper info       --model DIR\n"
        << "  aural whisper convert    --model DIR [--out FILE] [--q8]\n\n"
        << "options:\n"
        << "  --language LANG   language token, e.g. en, zh, or auto "
           "(default: en)\n"
        << "  --task TASK       transcribe or translate (default: transcribe)\n"
        << "  --max-tokens N    maximum generated tokens (default: 448)\n"
        << "  --iterations N    bench iterations (default: 3)\n"
        << "  --q8              quantize F32 linear weights on load\n"
        << "  --verbose         print model and timing details\n"
        << "\n"
        << "model directory must contain config.json, vocab.json,\n"
        << "added_tokens.json, and model.safetensors or model.audw.\n";
}

void print_timings(const Timings& timings) {
    const double total = timings.mel_ms + timings.encode_ms + timings.decode_ms;
    std::fprintf(stderr,
                 "whisper: audio %.2fs (%lld samples), chunks %lld, tokens "
                 "%lld\n",
                 static_cast<double>(timings.audio_samples) / kSampleRate,
                 static_cast<long long>(timings.audio_samples),
                 static_cast<long long>(timings.auralhunks),
                 static_cast<long long>(timings.tokens));
    std::fprintf(stderr,
                 "whisper: mel %.1f ms, encode %.1f ms, decode %.1f ms, "
                 "total %.1f ms\n",
                 timings.mel_ms, timings.encode_ms, timings.decode_ms, total);
}

int command_transcribe(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const auto audio_path = require_value(args, "--audio");
    ModelOptions model_options;
    model_options.quantize_q8 = args.flag("--q8");
    model_options.verbose = args.flag("--verbose");
    Model model = Model::load(model_dir, model_options);

    TranscribeOptions options;
    options.language = args.get("--language", "en");
    options.task = args.get("--task", "transcribe");
    if (options.task != "transcribe" && options.task != "translate") {
        throw std::runtime_error("--task must be transcribe or translate");
    }
    if (args.has("--max-tokens")) {
        options.max_tokens =
            parse_int(args.get("--max-tokens"), "--max-tokens");
    }
    options.verbose = args.flag("--verbose");

    const std::vector<float> audio = load_audio_16k_mono(audio_path);
    const TranscribeResult result = model.transcribe(audio, options);
    std::cout << result.text << "\n";
    if (model_options.verbose) {
        print_timings(result.timings);
    }
    return 0;
}

int command_bench(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const auto audio_path = require_value(args, "--audio");
    ModelOptions model_options;
    model_options.quantize_q8 = args.flag("--q8");
    model_options.verbose = args.flag("--verbose");
    Model model = Model::load(model_dir, model_options);

    TranscribeOptions options;
    options.language = args.get("--language", "en");
    options.task = args.get("--task", "transcribe");
    int iterations = 3;
    if (args.has("--iterations")) {
        iterations = parse_int(args.get("--iterations"), "--iterations");
        if (iterations < 1) {
            throw std::runtime_error("--iterations must be at least 1");
        }
    }

    const std::vector<float> audio = load_audio_16k_mono(audio_path);
    double total = 0.0;
    for (int i = 0; i < iterations; ++i) {
        const TranscribeResult result = model.transcribe(audio, options);
        const Timings& t = result.timings;
        const double sum = t.mel_ms + t.encode_ms + t.decode_ms;
        total += sum;
        std::fprintf(stderr,
                     "whisper: run %d: mel %.1f ms, encode %.1f ms, decode "
                     "%.1f ms, total %.1f ms\n",
                     i + 1, t.mel_ms, t.encode_ms, t.decode_ms, sum);
        if (i == 0) {
            std::cout << result.text << "\n";
        }
    }
    std::fprintf(stderr, "whisper: average total %.1f ms over %d run(s)\n",
                 total / iterations, iterations);
    return 0;
}

int command_info(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const Model model = Model::load(model_dir, {});
    const Config& config = model.config();
    const Tokenizer& tokenizer = model.tokenizer();
    std::cout << "model: " << model_dir << "\n"
              << "d_model: " << config.n_audio_state << "\n"
              << "encoder: " << config.n_audio_layer << " layers, "
              << config.n_audio_head << " heads, " << config.n_auraltx
              << " positions\n"
              << "decoder: " << config.n_text_layer << " layers, "
              << config.n_text_head << " heads, " << config.n_text_ctx
              << " positions\n"
              << "vocab: " << config.n_vocab << " (tokenizer has "
              << tokenizer.vocab_size() << " entries)\n"
              << "mel: " << config.n_mels << " bins, fft " << config.n_fft
              << ", hop " << config.hop_length << ", rate "
              << config.sample_rate << "\n"
              << "eot: " << tokenizer.find("<|endoftext|>") << "\n"
              << "sot: " << tokenizer.find("<|startoftranscript|>") << "\n"
              << "notimestamps: " << tokenizer.find("<|notimestamps|>") << "\n";
    return 0;
}

int command_convert(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const auto output = args.get("--out");
    return convert_model(model_dir, output, args.flag("--q8"));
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
        if (command == "transcribe") {
            return command_transcribe(args);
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
        std::cerr << "whisper: unknown command: " << command << "\n";
        print_usage();
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "whisper: " << error.what() << "\n";
        return 1;
    }
}

}  // namespace aural::whisper
