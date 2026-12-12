#include "aural/models/mms_tts/mms_tts.hpp"
#include "aural/models/silero_vad/silero_vad.hpp"
#include "aural/models/whisper/whisper.hpp"

#include <iostream>
#include <string>

// Thin dispatcher: no shared model interface, no tensor, no kernel, no weight
// format. Each model owns its command prefix and CLI.
int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "whisper") {
        return aural::whisper::cli_main(argc - 1, argv + 1);
    }
    if (argc >= 2 && std::string(argv[1]) == "vad") {
        return aural::silero_vad::cli_main(argc - 1, argv + 1);
    }
    if (argc >= 2 && std::string(argv[1]) == "tts") {
        return aural::mms_tts::cli_main(argc - 1, argv + 1);
    }

    std::cout << "aural: no model installed\n"
              << "available commands:\n"
              << "  whisper transcribe --model DIR --audio FILE\n"
              << "  whisper bench      --model DIR --audio FILE\n"
              << "  whisper info       --model DIR\n"
              << "  whisper convert    --model DIR [--out FILE] [--q8]\n"
              << "  vad run            --model DIR --audio FILE\n"
              << "  vad probs          --model DIR --audio FILE\n"
              << "  vad info           --model DIR\n"
              << "  vad convert        --model DIR [--out FILE]\n"
              << "  tts say            --model DIR --text TEXT --out FILE\n"
              << "  tts tokens         --model DIR --text TEXT\n"
              << "  tts info           --model DIR\n"
              << "  tts convert        --model DIR [--out FILE]\n";
    return argc >= 2 ? 1 : 0;
}
