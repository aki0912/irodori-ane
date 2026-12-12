// Modified for irodori-ane. See NOTICE.

#include <cstdio>
#include <exception>
#include <string>

#include "models.h"
#include "serve.h"
#include <stdexcept>
#include "voice.h"

namespace {

const char * kUsage =
    "usage: irodori-ane COMMAND ...\n"
    "  worker MODEL [options]           answers JSON Lines on stdin as speech.cpp's speech worker does\n"
    "  say MODEL --text TEXT -o OUT.wav speaks a text into a WAVE file\n"
    "  pull NAME[:TYPE]...              fetches models and prints their paths\n"
    "  voice [--lufs X | --keep-loudness] [--model MODEL] REF.wav... OUT.voice.gguf\n"
    "                                   makes a voice file from recordings\n"
    "  say and worker use MODEL.ane beside MODEL.gguf. Override with --ane DIR or use --cpu.\n"
    "  --version\n"
    "MODEL is a .gguf file or one of irodori-tts-v5-mf and irodori-tts-v5, with :q8_0 (the default) or :f16.\n";

}

int main(int argc, char ** argv) {
    const std::string command = argc > 1 ? argv[1] : "";
    if (command == "worker" || command == "say") return irodori::serve(argc, argv);
    try {
        if (command == "--version" || command == "version") {
            std::printf("irodori-ane %s\n", IRODORI_VERSION);
            return 0;
        }
        if (command == "pull") {
            if (argc < 3) throw std::runtime_error("usage: irodori-ane pull NAME[:TYPE]...");
            for (int i = 2; i < argc; i++) std::printf("%s\n", irodori::pull(argv[i]).c_str());
            return 0;
        }
        if (command == "voice") return irodori::voice(argc, argv);
        std::fputs(kUsage, command.empty() || command == "--help" || command == "-h" ? stdout : stderr);
        return command.empty() || command == "--help" || command == "-h" ? 0 : 2;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
