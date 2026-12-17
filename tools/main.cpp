// Modified for irodori-ane. See NOTICE.

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

#include "models.h"
#include "serve.h"
#include "setup.h"
#include "voice.h"

namespace {

const char * kUsage =
    "usage: irodori-ane COMMAND ...\n"
    "  setup [--mode standard|high | --model v5-mf|v5|pdd2 | --all] [--from DIR]   install and test models\n"
    "  models                              list installed models\n"
    "  doctor [--mode standard|high | --model v5-mf|v5|pdd2|pdd4 | --all]   verify hashes and synthesize a test phrase\n"
    "  bench [--mode standard|high | --model v5-mf|v5|pdd2|pdd4 | --all] [--runs N] [--text TEXT] [--decoder DIR]\n"
    "  say [MODEL] [TEXT | --text TEXT | --file FILE] [--mode standard|high | --model NAME] [-o OUT.wav]\n"
    "      Reads stdin without TEXT. Omit -o to play audio.\n"
    "  worker [MODEL | --mode standard|high] [options]           answers JSON Lines on stdin as speech.cpp's speech worker does\n"
    "  pull NAME[:TYPE]...              fetches models and prints their paths\n"
    "  voice [--lufs X | --keep-loudness] [--mode standard|high | --model MODEL] REF.wav... OUT.voice.gguf\n"
    "                                   makes a voice file from recordings\n"
    "  Modes: standard (default) = PDD2 + w384 W8A16, high = v5-mf + w768 W8A16. Both output 24 kHz.\n"
    "  say and worker use MODEL.ane beside MODEL.gguf. Override with --ane DIR or use --cpu.\n"
    "  v5-mf and pdd2: say, worker and bench accept --decoder DIR (24 kHz Core ML, w384 only for pdd2).\n"
    "  --all selects the distributed v5-mf and v5 models for setup, doctor and bench.\n"
    "  --version\n"
    "MODEL accepts v5-mf, v5, pdd2, pdd4, a .gguf file or a full model name.\n";

}

int main(int argc, char ** argv) {
    const std::string command = argc > 1 ? argv[1] : "";
    if (command == "worker" || command == "say") return irodori::serve(argc, argv);
    try {
        if (command == "--version" || command == "version") {
            std::printf("irodori-ane %s\n", IRODORI_VERSION);
            return 0;
        }
        if (command == "setup" || command == "models" || command == "doctor" || command == "bench")
            return irodori::setup_command(argc, argv);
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
