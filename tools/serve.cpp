// Modified for irodori-ane. See NOTICE.
// The commands worker and say.
//
//   irodori-ane worker [MODEL] [--add-voice NAME=FILE]... [--threads N] [--precision f32|bf16|int8] [request options]
//   irodori-ane say [MODEL] [TEXT | --text TEXT | --file FILE] [-o OUT.wav] [--model NAME] [request options]
//
// The worker reads JSON Lines on stdin and answers on stdout as speech.cpp's `speech worker` does for synthesis: a
// `ready` line, then for each {"type":"synthesize","id","text","voice",...options} its `chunk` lines (base64 of 16-bit
// little-endian mono samples at the model's rate) and one `end` or `error`. The options are speech.cpp's, by its names
// (src/options.cpp lists them); given as flags in kebab-case (--cfg-scale-text 4) they are the default of every
// request. The voice files are those `speech voice` writes. --precision chooses what the matrix products multiply
// (src/kernels.h); f32 by default. MODEL is a .gguf file or a model's name, fetched the first time (tools/models.h).
// Messages about the run go to stderr.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>

#include "error.h"
#include "models.h"
#include "serve.h"
#include "json.h"
#include "options.h"
#include "process.h"
#include "synthesizer.h"
#include "wav.h"

namespace irodori {

namespace {

std::vector<int16_t> pcm16(const std::vector<float> & samples) {
    std::vector<int16_t> out(samples.size());
    for (size_t i = 0; i < samples.size(); i++) out[i] = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, samples[i])) * 32767.0f);
    return out;
}

/** The command line: the program's own flags, and the request options as text until the model says their types. */
struct CommandLine {
    std::string model, text, out, voice;
    std::map<std::string, std::string> voices;
    std::vector<std::pair<std::string, std::string>> flags;  // option name, its text ("" for a boolean alone)
    std::string ane, decoder;
    std::optional<Mode> mode;
    bool cpu = false;
    int threads = 0;
    Precision precision = Precision::F32;
};

CommandLine parse(int argc, char ** argv) {
    const bool speaking = std::string(argv[1]) == "say";
    CommandLine o;
    o.model = mode_model(Mode::Standard);
    bool model_set = false, text_set = false;
    std::string input_file;
    auto set_text = [&](const std::string & text) {
        if (text_set || !input_file.empty()) throw std::runtime_error("choose one text input: positional text, --text, --file or stdin");
        text_set = true;
        o.text = text;
    };
    int at = 2;
    if (!speaking && at < argc && argv[at][0] != '-') {
        o.model = argv[at++];
        model_set = true;
    }
    for (int i = at; i < argc; i++) {
        std::string a = argv[i], inline_value;
        bool has_inline = false;
        if (const size_t eq = a.find('='); a.rfind("--", 0) == 0 && eq != std::string::npos) {
            inline_value = a.substr(eq + 1);
            a = a.substr(0, eq);
            has_inline = true;
        }
        auto value = [&]() -> std::string {
            if (has_inline) return inline_value;
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--mode") {
            if (o.mode) throw std::runtime_error("give --mode once");
            o.mode = parse_mode(value());
        } else if (a == "--model") {
            if (model_set) throw std::runtime_error("give the model once");
            o.model = value();
            if (o.model.empty()) throw std::runtime_error("--model needs a model name or GGUF file");
            model_set = true;
        } else if (a == "--file" && speaking) {
            if (text_set || !input_file.empty()) throw std::runtime_error("choose one text input: positional text, --text, --file or stdin");
            input_file = value();
            if (input_file.empty()) throw std::runtime_error("--file needs a filename");
        } else if (a == "--add-voice") {
            const std::string v = value();
            const size_t eq = v.find('=');
            if (eq == std::string::npos || eq == 0) throw std::runtime_error("--add-voice takes NAME=FILE");
            o.voices[v.substr(0, eq)] = v.substr(eq + 1);
        } else if (a == "--ane") {
            o.ane = value();
        } else if (a == "--decoder") {
            if (!o.decoder.empty()) throw std::runtime_error("give --decoder once");
            o.decoder = value();
            if (o.decoder.empty()) throw std::runtime_error("--decoder needs a Core ML bundle directory");
        } else if (a == "--cpu" && !has_inline) {
            o.cpu = true;
        } else if (a == "--threads") {
            o.threads = std::stoi(value());
        } else if (a == "--precision") {
            o.precision = parse_precision(value());
        } else if (a == "--text") {
            set_text(value());
        } else if (a == "-o" || (a == "--output" && speaking)) {
            o.out = value();
            if (o.out.empty()) throw std::runtime_error("output filename is empty");
        } else if (a == "--voice" && std::string(argv[1]) == "say") {
            o.voice = value();
        } else if (a == "--" && speaking) {
            if (i + 2 != argc) throw std::runtime_error("give one quoted text after --");
            set_text(argv[++i]);
        } else if (a.rfind("--", 0) == 0) {
            std::string name = a.substr(2);
            std::replace(name.begin(), name.end(), '-', '_');
            // A boolean flag alone means true; whether it is a boolean is known once the model is read.
            const bool next_is_value = has_inline || (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0);
            o.flags.push_back({name, next_is_value ? value() : ""});
        } else if (speaking && !a.empty() && a[0] != '-') {
            const bool named_model = a == "v5" || a == "v5-mf" || a == "mf" || a == "pdd2" || a == "pdd4" ||
                a.rfind("irodori-tts-v5", 0) == 0 ||
                (a.size() >= 5 && a.compare(a.size() - 5, 5, ".gguf") == 0);
            if (i == 2 && named_model && !model_set) {
                o.model = a;
                model_set = true;
            } else set_text(a);
        } else {
            throw std::runtime_error("unknown argument " + a);
        }
    }
    if (o.mode && (model_set || o.cpu || !o.decoder.empty() || !o.ane.empty()))
        throw std::runtime_error("--mode cannot be combined with --model, --decoder, --ane or --cpu");
    if (!model_set && !o.cpu && o.decoder.empty() && o.ane.empty() && !o.mode) o.mode = Mode::Standard;
    if (o.mode) o.model = mode_model(*o.mode);
    if (speaking) {
        constexpr size_t max_text_bytes = 1024 * 1024;
        auto read_text = [&](std::istream & stream) {
            char buffer[4096];
            while (stream.read(buffer, sizeof buffer) || stream.gcount()) {
                o.text.append(buffer, (size_t) stream.gcount());
                if (o.text.size() > max_text_bytes) throw std::runtime_error("text exceeds 1 MiB");
            }
            if (stream.bad()) throw std::runtime_error("could not read text input");
        };
        if (!input_file.empty() && input_file != "-") {
            std::ifstream input(input_file, std::ios::binary);
            if (!input) throw std::runtime_error("cannot read text file " + input_file);
            read_text(input);
        } else if (input_file == "-" || !text_set) {
            if (isatty(STDIN_FILENO)) throw std::runtime_error("give text, --text TEXT, --file FILE, or pipe text on stdin");
            read_text(std::cin);
        }
        if (o.text.size() >= 3 && o.text.compare(0, 3, "\xef\xbb\xbf") == 0) o.text.erase(0, 3);
        if (o.text.size() > max_text_bytes) throw std::runtime_error("text exceeds 1 MiB");
        if (o.text.find_first_not_of(" \t\r\n") == std::string::npos) throw std::runtime_error("text is empty");
        if (o.out.empty() && !on_path("afplay")) throw std::runtime_error("afplay is unavailable; save a WAV with -o FILE.wav");
    }
    return o;
}

/** The flags as option values, each checked against the model, so that a wrong one stops the program before it serves. */
Values flag_values(const CommandLine & o, const Options & options) {
    Values values;
    for (const auto & [name, text] : o.flags) {
        if (!options.known(name)) throw std::runtime_error("no option --" + name);
        const JsonScalar v = text.empty() && options.boolean(name) ? JsonScalar(true) : options.parse(name, text);
        options.check(name, v);
        values[name] = v;
    }
    return values;
}

/** ,"stages":{"text":[seconds, multiply-adds],...}, for bench/'s shares of the peak. */
std::string stages_json(const StageCounts & s) {
    std::string out = ",\"stages\":{";
    for (int i = 0; i < kStages; i++) {
        char item[96];
        std::snprintf(item, sizeof item, "%s\"%s\":[%.4f,%.0f]", i ? "," : "", kStageNames[i], s.seconds[i], s.macs[i]);
        out += item;
    }
    return out + "}";
}

void say(const std::string & line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

std::string error_line(const std::string & id, const std::string & code, const std::string & option, const std::string & message) {
    return "{\"type\":\"error\"" + (id.empty() ? std::string() : ",\"id\":" + json_string(id)) + ",\"error\":{\"code\":\"" + code +
           "\",\"option\":" + (option.empty() ? std::string("null") : json_string(option)) + ",\"message\":" + json_string(message) + "}}";
}

int worker(const CommandLine & o, Synthesizer & synth, const Options & options, const Gguf & model) {
    const Values defaults = flag_values(o, options);
    std::map<std::string, Voice> voices;
    voices["none"] = Voice{};
    for (const auto & [name, path] : o.voices) voices[name] = synth.load_voice(path);
    std::string names;
    for (const auto & [name, voice] : voices) names += (names.empty() ? "" : ",") + json_string(name);
    say("{\"type\":\"ready\",\"protocol\":4,\"defaults\":" + values_json(defaults) + ",\"model\":{\"name\":" + json_string(model.str("general.name")) +
        ",\"sample_rate\":" + std::to_string(synth.sample_rate()) + ",\"voices\":[" + names + "]}}");
    std::random_device device;
    for (std::string line; std::getline(std::cin, line);) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::string id;
        try {
            const auto request = parse_flat_object(line);
            const auto member = [&](const char * key) -> const JsonScalar * {
                const auto it = request.find(key);
                return it == request.end() || std::holds_alternative<std::nullptr_t>(it->second) ? nullptr : &it->second;
            };
            const JsonScalar * id_value = member("id");
            if (!id_value || !std::holds_alternative<std::string>(*id_value)) throw RequestError("invalid_argument", "a request needs a string id", "id");
            id = std::get<std::string>(*id_value);
            const JsonScalar * type = member("type");
            if (!type || !std::holds_alternative<std::string>(*type)) throw RequestError("invalid_argument", "a request needs a type", "type");
            const std::string kind = std::get<std::string>(*type);
            if (kind == "cancel") continue;
            if (kind != "synthesize") {
                throw RequestError("unsupported",
                                   kind == "chunk" ? "irodori-ane does not continue preceding speech" : "this worker answers synthesize alone", "type");
            }
            const JsonScalar * text = member("text");
            if (!text || !std::holds_alternative<std::string>(*text)) throw RequestError("invalid_argument", "a synthesis needs a text", "text");
            Values values = defaults;
            for (const auto & [key, value] : request) {
                if (key != "type" && key != "id" && key != "text") values[key] = value;
            }
            const auto voice = values.find("voice");
            if (voice == values.end() || !std::holds_alternative<std::string>(voice->second)) {
                throw RequestError("invalid_argument", "a synthesis needs a voice: none or one added", "voice");
            }
            const auto found = voices.find(std::get<std::string>(voice->second));
            if (found == voices.end()) throw RequestError("invalid_argument", "no voice named " + std::get<std::string>(voice->second) + " was added", "voice");
            const uint64_t drawn = ((uint64_t) device() << 32 | device()) & ((1ull << 53) - 1);
            const Request r = options.request(std::get<std::string>(*text), values, drawn);
            const Synthesizer::Result result = synth.synthesize(r, found->second);
            const std::vector<int16_t> pcm = pcm16(result.samples);
            const size_t chunk_samples = (size_t)synth.sample_rate();
            for (size_t at = 0, seq = 0; at < pcm.size(); at += chunk_samples, seq++) {
                const size_t n = std::min(chunk_samples, pcm.size() - at);
                say("{\"type\":\"chunk\",\"id\":" + json_string(id) + ",\"seq\":" + std::to_string(seq) + ",\"pcm\":\"" +
                    base64(reinterpret_cast<const uint8_t *>(pcm.data() + at), n * 2) + "\"}");
            }
            char times[160];
            std::snprintf(times, sizeof times, ",\"frames\":%d,\"text_seconds\":%.3f,\"sampling_seconds\":%.3f,\"codec_seconds\":%.3f", result.frames,
                          result.text_seconds, result.sampling_seconds, result.codec_seconds);
            say("{\"type\":\"end\",\"id\":" + json_string(id) + ",\"seed\":" + std::to_string(r.seed) + ",\"samples\":" + std::to_string(pcm.size()) +
                ",\"stop\":\"complete\"" + times + stages_json(result.stages) + "}");
        } catch (const RequestError & e) {
            say(error_line(id, e.code, e.option, e.what()));
        } catch (const std::exception & e) {
            say(error_line(id, "internal", "", e.what()));
        }
    }
    return 0;
}

struct PlaybackFile {
    std::filesystem::path directory;
    PlaybackFile() {
        std::string pattern = (std::filesystem::temp_directory_path() / "irodori-play-XXXXXX").string();
        std::vector<char> buffer(pattern.begin(), pattern.end());
        buffer.push_back('\0');
        const char * made = mkdtemp(buffer.data());
        if (!made) throw std::runtime_error("cannot create temporary playback directory");
        directory = made;
    }
    ~PlaybackFile() {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
    }
};

int say_command(const CommandLine & o, Synthesizer & synth, const Options & options) {
    const Voice voice = o.voice.empty() || o.voice == "none" ? Voice{} : synth.load_voice(o.voice);
    const Request r = options.request(o.text, flag_values(o, options), 0);
    const Synthesizer::Result result = synth.synthesize(r, voice);
    if (o.out.empty()) {
        PlaybackFile temporary;
        const std::string wav = (temporary.directory / "speech.wav").string();
        write_wav(wav, result.samples, synth.sample_rate());
        const auto played = run({"afplay", wav}, false);
        if (played.code != 0) throw std::runtime_error("afplay failed with exit code " + std::to_string(played.code));
    } else write_wav(o.out, result.samples, synth.sample_rate());
    const double seconds = (double) result.samples.size() / synth.sample_rate();
    const double total = result.text_seconds + result.sampling_seconds + result.codec_seconds;
    std::fprintf(stderr, "%.2f s of speech, %d frames, %lld tokens: text %.3f s, sampling %.3f s, codec %.3f s, RTFx %.2f\n", seconds, result.frames,
                 (long long) result.tokens, result.text_seconds, result.sampling_seconds, result.codec_seconds, seconds / total);
    return 0;
}

}  // namespace

int serve(int argc, char ** argv) {
    const std::string command = argv[1];
    try {
        if (argc == 3 && (std::string(argv[2]) == "--help" || std::string(argv[2]) == "-h")) {
            std::puts("usage: irodori-ane say [TEXT | --text TEXT | --file FILE] [--mode standard|high | --model MODEL] [-o FILE.wav]\n"
                      "       irodori-ane worker [MODEL | --mode standard|high] [--add-voice NAME=FILE]\n"
                      "Without text, reads UTF-8 from stdin. Without -o, plays audio with afplay.\n"
                      "For v5-mf and pdd2, --decoder DIR selects a distilled 24 kHz Core ML decoder (w384 only for pdd2).\n"
                      "Default: PDD2 + w384 W8A16. Use --mode high for v5-mf + w768 W8A16. --file - also reads stdin. Other synthesis options are unchanged.");
            return 0;
        }
        CommandLine o = parse(argc, argv);
        if (o.threads > 0) set_threads(o.threads);
        const char * why = nullptr;
        const Kernels kernels = select_kernels(o.precision, &why);
        std::fprintf(stderr, "kernels: %s (%s), %s, %d threads\n", kernels.name, why, precision_name(kernels.precision), threads());
        if (o.cpu && !o.decoder.empty()) throw std::runtime_error("--decoder requires Core ML");
        if (o.cpu && !o.ane.empty()) throw std::runtime_error("--cpu and --ane are mutually exclusive");
        if (!o.cpu && o.precision != Precision::F32) throw std::runtime_error("bf16 and int8 require --cpu");
        std::string path;
        if (o.mode) {
            auto root = mode_root(*o.mode);
            path = (root / (o.model + ".gguf")).string();
            if (!mode_ready(*o.mode, root))
                throw std::runtime_error(std::string("missing mode assets; run irodori-ane setup --mode ") + mode_name(*o.mode));
            o.decoder = decoder_path_for(*o.mode, root).string();
        } else {
            path = model_file(o.model, !o.cpu && o.ane.empty());
        }
        const Gguf model(path);
        std::unique_ptr<Ane> ane;
        if (!o.cpu) {
            const std::string dir = o.ane.empty() ? std::filesystem::path(path).replace_extension(".ane").string() : o.ane;
            ane = std::make_unique<Ane>(model, dir, o.decoder, o.mode ? mode_width(*o.mode) : 0);
            std::fprintf(stderr, "Core ML CPU+ANE, tile %d\n", ane->tile());
        }
        Synthesizer synth(model, kernels, ane.get());
        const Options options(model, synth);
        return command == "worker" ? worker(o, synth, options, model) : say_command(o, synth, options);
    } catch (const std::exception & e) {
        const RequestError * request = dynamic_cast<const RequestError *>(&e);
        if (command == "worker") {
            say("{\"type\":\"fatal\",\"error\":{\"code\":\"" + (request ? request->code : std::string("model_file")) + "\",\"option\":" +
                (request ? json_string(request->option) : std::string("null")) + ",\"message\":" + json_string(e.what()) + "}}");
        } else {
            std::fprintf(stderr, "error: %s\n", e.what());
        }
        return 1;
    }
}

}  // namespace irodori
