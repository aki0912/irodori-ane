#include "setup.h"
#include "models.h"
#include "sha256.h"
#include "process.h"
#include "synthesizer.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <stdio.h>
#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

namespace fs = std::filesystem;
namespace irodori {

fs::path setup_dir() {
    if (const char * p = std::getenv("IRODORI_MODEL_DIR"); p && *p) {
        if (!fs::path(p).is_absolute()) throw std::runtime_error("IRODORI_MODEL_DIR must be an absolute path");
        return p;
    }
    const char * home = std::getenv("HOME");
    if (!home || !*home) throw std::runtime_error("set HOME or IRODORI_MODEL_DIR");
    return fs::path(home) / "Library" / "Application Support" / "irodori-ane" / "v4";
}

namespace {
struct Member { std::string name; uint64_t size; std::string hash; };
struct Bundle { std::string key; CatalogFile archive; std::vector<Member> files; };
const Bundle bundles[] = {
#include "bundles.inc"
};
#include "codec-v4.inc"

const Bundle & bundle(const std::string & key) {
    for (const auto & b : bundles) if (b.key == key) return b;
    throw std::logic_error("unknown Core ML model");
}

const CatalogModel & model(const std::string & key) {
    for (const auto & m : catalog())
        if (m.name == (key == "mf" ? "irodori-tts-v5-mf" : "irodori-tts-v5")) return m;
    throw std::logic_error("no GGUF entry");
}

bool matches(const fs::path & path, uint64_t size, const std::string & hash, bool deep) {
    return !fs::is_symlink(path) && fs::is_regular_file(path) && fs::file_size(path) == size &&
           (!deep || sha256_of(path) == hash);
}

bool valid(const fs::path & dir, const Bundle & b, bool deep) {
    if (fs::is_symlink(dir) || !fs::is_directory(dir)) return false;
    for (const auto & file : b.files)
        if (!matches(dir / file.name, file.size, file.hash, deep)) return false;
    return true;
}

struct SetupStage {
    fs::path path;
    int lock = -1;
    explicit SetupStage(const fs::path & root) {
        fs::create_directories(root);
        std::string pattern = (root / ".setup-XXXXXX").string();
        if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot create setup directory");
        path = pattern;
        lock = open(root.c_str(), O_RDONLY | O_CLOEXEC);
        if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB) != 0) {
            if (lock >= 0) close(lock);
            fs::remove(path);
            throw std::runtime_error("cannot lock model directory, check for another setup");
        }
    }
    ~SetupStage() {
        std::error_code ec;
        fs::remove_all(path, ec);
        close(lock);
    }
};

void install_bundle(const fs::path & root, const SetupStage & stage, const fs::path & from, const Bundle & b) {
    const auto out = root / (b.key + ".ane");
    if (valid(out, b, true)) return;
    const bool upgrade = b.key == "codec" && valid(out, original_codec, true);
    if (!upgrade && (fs::exists(out) || fs::is_symlink(out)))
        throw std::runtime_error("unexpected contents in " + out.string() + ", move it aside and run setup again");
    const auto & zip = b.archive;
    const std::string tag = b.key == "codec" ? "coreml-v4.1" : "coreml-v4";
    const auto url = "https://github.com/aki0912/irodori-ane/releases/download/" + tag + "/" + zip.file;
    const auto src = from.empty() ? fetch_file(root / ".downloads" / tag / zip.file, zip, url) : from / zip.file;
    if (!matches(src, zip.size, zip.sha256, true)) throw std::runtime_error("invalid archive: " + src.string());
    if (run({"ditto", "-x", "-k", src.string(), stage.path.string()}, false).code ||
        !valid(stage.path / out.filename(), b, true))
        throw std::runtime_error("invalid extracted model: " + zip.file);
    const auto staged = stage.path / out.filename();
    if (upgrade) {
        const auto backup = root / "codec-before-0.3.0.ane";
        if (renamex_np(staged.c_str(), backup.c_str(), RENAME_EXCL))
            throw fs::filesystem_error("cannot reserve codec backup", backup, {errno, std::generic_category()});
        if (renamex_np(out.c_str(), backup.c_str(), RENAME_SWAP)) {
            const std::error_code error(errno, std::generic_category());
            fs::rename(backup, staged);
            throw fs::filesystem_error("cannot upgrade codec", out, error);
        }
        std::cout << "Previous codec saved in " << backup.string() << std::endl;
    } else {
        fs::rename(staged, out);
    }
    if (from.empty()) fs::remove(src);
}

void install_model(const fs::path & root, const SetupStage & stage, const fs::path & from, const std::string & key) {
    const auto & m = model(key);
    const auto & file = m.files.front();
    const auto target = root / (key + ".gguf");
    if (!fs::exists(target) && !fs::is_symlink(target)) {
        if (from.empty()) {
            fetch_file(target, file, "https://huggingface.co/" + m.repository + "/resolve/" + m.revision + "/" + file.file);
        } else {
            auto src = from / target.filename();
            if (!fs::exists(src)) src = from / file.file;
            auto copy = stage.path / target.filename();
            fs::copy_file(src, copy);
            if (!matches(copy, file.size, file.sha256, true)) throw std::runtime_error("invalid GGUF: " + src.string());
            fs::rename(copy, target);
        }
    } else if (!matches(target, file.size, file.sha256, true)) {
        throw std::runtime_error("unexpected GGUF, move it aside and retry: " + target.string());
    }
    install_bundle(root, stage, from, bundle(key));
}

void test_synthesis(const fs::path & root, const std::string & key, bool benchmark) {
    Gguf gguf((root / (key + ".gguf")).string());
    auto kernels = select_kernels(Precision::F32);
    Ane ane(gguf, (root / (key + ".ane")).string());
    Synthesizer synth(gguf, kernels, &ane);
    Request req;
    req.text = "おはようございます。今日はいい天気ですね。";
    req.seed = 42;
    std::vector<double> times;
    for (int i = 0; i < (benchmark ? 4 : 1); ++i) {
        auto predictions = ane.predictions();
        auto start = std::chrono::steady_clock::now();
        auto result = synth.synthesize(req, {});
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        double energy = 0;
        for (float x : result.samples) energy += x * x;
        if (ane.predictions() == predictions || !std::isfinite(energy) || energy < 1e-6)
            throw std::runtime_error("synthesis check failed");
        if (i > 0) times.push_back(elapsed);
        if (i == 3) {
            std::sort(times.begin(), times.end());
            double duration = (double)result.samples.size() / synth.sample_rate();
            std::printf("audio %.2f s, warm median %.3f s, RTFx %.2f (3 runs)\n", duration, times[1], duration / times[1]);
        }
    }
}
}

int setup_command(int argc, char ** argv) {
    std::string cmd = argv[1], selected;
    fs::path from;
    bool all = false;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::cout << "usage: irodori-ane " << cmd << " [--model v5-mf|v5 | --all]"
                      << (cmd == "setup" ? " [--from DIR]" : "") << "\n";
            return 0;
        }
        if (arg == "--model" && selected.empty() && i+1 < argc) {
            selected = argv[++i];
            if (selected == "v5-mf") selected = "mf";
            if (selected != "mf" && selected != "v5") throw std::runtime_error("choose v5-mf or v5");
        } else if (arg == "--all") all = true;
        else if (cmd == "setup" && arg == "--from" && i+1 < argc && from.empty()) {
            from = argv[++i];
            if (from.empty() || !fs::is_directory(from)) throw std::runtime_error("--from needs a local directory");
        } else throw std::runtime_error("invalid argument: " + arg);
    }
    if (all && !selected.empty()) throw std::runtime_error("choose --model or --all");
    const auto root = setup_dir();
    if (cmd == "setup" && !from.empty()) from = fs::absolute(from);
    std::cout << "Models: " << root.string() << std::endl;
    if (selected.empty() && cmd == "models") all = true;
    const auto keys = all ? std::vector<std::string>{"mf","v5"} : std::vector<std::string>{selected.empty() ? "mf" : selected};
    if (cmd == "setup") {
        SetupStage stage(root);
        install_bundle(root, stage, from, bundle("codec"));
        for (const auto & key : keys) install_model(root, stage, from, key);
    }
    bool ok = true;
    for (const auto & key : keys) {
        const auto & m = model(key);
        const auto & file = m.files.front();
        const bool check = cmd == "doctor";
        bool ready = matches(root / (key + ".gguf"), file.size, file.sha256, check) &&
                     valid(root / (key + ".ane"), bundle(key), check) && valid(root / "codec.ane", bundle("codec"), check);
        std::cout << m.name << (ready ? " installed" : " missing or incomplete") << std::endl;
        if (ready && cmd != "models") {
            std::cout << "Checking synthesis..." << std::endl;
            test_synthesis(root, key, cmd == "bench");
            std::cout << "OK" << std::endl;
        }
        if (!ready) ok = false;
    }
    return ok || cmd == "models" ? 0 : 1;
}
}
