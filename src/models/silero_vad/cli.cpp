#include "aural/models/silero_vad/silero_vad.hpp"

#include "aural/common/audio.hpp"

#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace aural::silero_vad {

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
    static const std::set<std::string> kBooleanFlags = {"--json", "--verbose",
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

Options options_from_arguments(const Arguments& args) {
    Options options;
    if (args.has("--threshold")) {
        options.threshold = parse_float(args.get("--threshold"), "--threshold");
    }
    if (args.has("--neg-threshold")) {
        options.neg_threshold =
            parse_float(args.get("--neg-threshold"), "--neg-threshold");
    }
    if (args.has("--min-speech-ms")) {
        options.min_speech_ms =
            parse_int(args.get("--min-speech-ms"), "--min-speech-ms");
    }
    if (args.has("--min-silence-ms")) {
        options.min_silence_ms =
            parse_int(args.get("--min-silence-ms"), "--min-silence-ms");
    }
    if (args.has("--speech-pad-ms")) {
        options.speech_pad_ms =
            parse_int(args.get("--speech-pad-ms"), "--speech-pad-ms");
    }
    if (args.has("--max-speech-s")) {
        options.max_speech_s =
            parse_float(args.get("--max-speech-s"), "--max-speech-s");
    }
    if (args.has("--min-silence-at-max-speech-ms")) {
        options.min_silence_at_max_speech_ms =
            parse_int(args.get("--min-silence-at-max-speech-ms"),
                      "--min-silence-at-max-speech-ms");
    }
    return options;
}

void print_usage() {
    std::cout
        << "aural vad - Silero VAD v5 voice activity detection\n\n"
        << "usage:\n"
        << "  aural vad run     --model DIR --audio FILE [options]\n"
        << "  aural vad probs   --model DIR --audio FILE\n"
        << "  aural vad bench   --model DIR --audio FILE [--iterations N]\n"
        << "  aural vad info    --model DIR\n"
        << "  aural vad convert --model DIR [--out FILE]\n\n"
        << "options:\n"
        << "  --threshold T              speech threshold (default: 0.5)\n"
        << "  --neg-threshold T          exit threshold (default: T - 0.15)\n"
        << "  --min-speech-ms N          drop shorter regions (default: 250)\n"
        << "  --min-silence-ms N         silence needed to split (default: "
           "100)\n"
        << "  --speech-pad-ms N          pad each side (default: 30)\n"
        << "  --max-speech-s S           split longer regions (default: inf)\n"
        << "  --min-silence-at-max-speech-ms N\n"
        << "                             preferred cut silence (default: 98)\n"
        << "  --json                     print JSON segments\n"
        << "  --iterations N             bench iterations (default: 3)\n"
        << "  --verbose                  print model and timing details\n"
        << "\n"
        << "model directory must contain model.safetensors or model.audw.\n"
        << "convert the official ONNX checkpoint with:\n"
        << "  python tools/export_silero_vad.py silero_vad.onnx --out DIR\n";
}

void print_timings(const Result& result) {
    const double seconds =
        static_cast<double>(result.timings.audio_samples) / kSampleRate;
    const double realtime = result.timings.probs_ms > 0.0
                              ? seconds * 1000.0 / result.timings.probs_ms
                              : 0.0;
    std::fprintf(stderr,
                 "vad: audio %.2fs (%lld samples), windows %lld, segments "
                 "%zu, probs %.1f ms (%.1fx realtime)\n",
                 seconds, static_cast<long long>(result.timings.audio_samples),
                 static_cast<long long>(result.timings.windows),
                 result.segments.size(), result.timings.probs_ms, realtime);
}

int command_run(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const auto audio_path = require_value(args, "--audio");
    const Model model = Model::load(model_dir, args.flag("--verbose"));
    const std::vector<float> audio = read_wav_mono(audio_path, kSampleRate);
    const Result result = model.evaluate(audio, options_from_arguments(args));

    if (args.flag("--json")) {
        std::cout << "[";
        for (size_t i = 0; i < result.segments.size(); ++i) {
            if (i != 0) {
                std::cout << ",";
            }
            const Segment& segment = result.segments[i];
            std::cout << "{\"start\":"
                      << static_cast<double>(segment.start) / kSampleRate
                      << ",\"end\":"
                      << static_cast<double>(segment.end) / kSampleRate
                      << ",\"start_sample\":" << segment.start
                      << ",\"end_sample\":" << segment.end << "}";
        }
        std::cout << "]\n";
    } else {
        for (const Segment& segment : result.segments) {
            std::printf("%.3f %.3f\n",
                        static_cast<double>(segment.start) / kSampleRate,
                        static_cast<double>(segment.end) / kSampleRate);
        }
    }
    if (args.flag("--verbose")) {
        print_timings(result);
    }
    return 0;
}

int command_probs(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const auto audio_path = require_value(args, "--audio");
    const Model model = Model::load(model_dir, args.flag("--verbose"));
    const std::vector<float> audio = read_wav_mono(audio_path, kSampleRate);
    Timings timings;
    const std::vector<float> probs = model.speech_probs(audio, &timings);
    for (size_t i = 0; i < probs.size(); ++i) {
        const int64_t sample = static_cast<int64_t>(i) * kWindowSamples;
        std::printf("%lld %lld %.6f %.6f\n", static_cast<long long>(i),
                    static_cast<long long>(sample),
                    static_cast<double>(sample) / kSampleRate,
                    static_cast<double>(probs[i]));
    }
    if (args.flag("--verbose")) {
        std::fprintf(stderr, "vad: %lld windows in %.1f ms\n",
                     static_cast<long long>(timings.windows), timings.probs_ms);
    }
    return 0;
}

int command_bench(const Arguments& args) {
    const auto model_dir = require_value(args, "--model");
    const auto audio_path = require_value(args, "--audio");
    const Model model = Model::load(model_dir, args.flag("--verbose"));
    const std::vector<float> audio = read_wav_mono(audio_path, kSampleRate);

    int iterations = 3;
    if (args.has("--iterations")) {
        iterations = parse_int(args.get("--iterations"), "--iterations");
        if (iterations < 1) {
            throw std::runtime_error("--iterations must be at least 1");
        }
    }

    const double seconds = static_cast<double>(audio.size()) / kSampleRate;
    double total = 0.0;
    for (int i = 0; i < iterations; ++i) {
        Timings timings;
        const std::vector<float> probs = model.speech_probs(audio, &timings);
        total += timings.probs_ms;
        std::fprintf(stderr,
                     "vad: run %d: %lld windows, %.1f ms (%.1fx realtime)\n",
                     i + 1, static_cast<long long>(timings.windows),
                     timings.probs_ms, seconds * 1000.0 / timings.probs_ms);
        if (i == 0) {
            std::fprintf(stderr, "vad: first probability %.6f\n",
                         static_cast<double>(probs.front()));
        }
    }
    std::fprintf(stderr, "vad: average %.1f ms over %d run(s)\n",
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
              << "window: " << config.window_samples << " samples\n"
              << "context: " << config.context_samples << " samples\n"
              << "state: " << config.state_size << "\n"
              << "stft: " << config.fft_size << " fft, " << config.hop_samples
              << " hop, " << config.frequency_bins << " bins\n";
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
    std::fprintf(stderr, "vad: wrote %s (%zu tensors)\n",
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
        if (command == "run") {
            return command_run(args);
        }
        if (command == "probs") {
            return command_probs(args);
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
        std::cerr << "vad: unknown command: " << command << "\n";
        print_usage();
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "vad: " << error.what() << "\n";
        return 1;
    }
}

}  // namespace aural::silero_vad
