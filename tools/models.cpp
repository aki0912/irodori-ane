// Modified for irodori-ane. See NOTICE.
#include "models.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <unistd.h>

#include "process.h"
#include "sha256.h"
#include "setup.h"

namespace fs = std::filesystem;

namespace irodori {

// speech.cpp 3df264c's tools/catalog/catalog.json for the two models this runtime runs; a file is fetched from the
// repository at the pinned revision and must have the SHA-256 given. Its default type is speech.cpp's too.
const std::vector<CatalogModel> & catalog() {
    static const std::vector<CatalogModel> models = {
        {"irodori-tts-v5-mf", "sakasegawa/Irodori-TTS-v5-Small-MF-GGUF", "6b7f6db8ff613a2c176af66abca74abef3164246", "q8_0",
         {{"q8_0", "Irodori-TTS-1.3B-MF-v5-Q8_0.gguf", 1647491296, "4f490910588f6ca63165a397c822f7435d438830bbcbb68b36682c96b163d507"},
          {"f16", "Irodori-TTS-1.3B-MF-v5-F16.gguf", 2727357792, "9e4bff4595942fd2ac24fbeb05aeb98a421fd46cafe9ec95dd7c20dbee298b9d"}}},
        {"irodori-tts-v5", "sakasegawa/Irodori-TTS-v5-Small-GGUF", "2ee8d8a2446038ea34ef09d55f5c0ad51251af33", "q8_0",
         {{"q8_0", "Irodori-TTS-1.3B-v5-Q8_0.gguf", 1658369632, "b7e32a22df96c0de6c720b8f1fefcb44e4f4f2660e8e55d1ca310e703ac6cda7"},
          {"f16", "Irodori-TTS-1.3B-v5-F16.gguf", 2747820800, "b24bd6f61a26f4e85e75b03581974c50c7fb933fd5397a311ffc23f3c4eada75"}}},
    };
    return models;
}

namespace {

fs::path environment(const char * name) {
    const char * value = std::getenv(name);
    return value ? fs::path(value) : fs::path();
}

struct Choice {
    const CatalogModel * model;
    const CatalogFile * file;
};

Choice choose(const std::string & argument) {
    const size_t colon = argument.find(':');
    std::string name = argument.substr(0, colon);
    if (name == "mf" || name == "v5-mf") name = "irodori-tts-v5-mf";
    if (name == "v5") name = "irodori-tts-v5";
    for (const CatalogModel & m : catalog()) {
        if (m.name != name) continue;
        const std::string type = colon == std::string::npos ? m.type : argument.substr(colon + 1);
        for (const CatalogFile & f : m.files) {
            if (f.type == type) return {&m, &f};
        }
        throw std::runtime_error(name + " has no type " + type + "; its types are q8_0 and f16");
    }
    std::string names;
    for (const CatalogModel & m : catalog()) names += (names.empty() ? "" : ", ") + m.name;
    throw std::runtime_error("\"" + argument + "\" is neither a model file, whose path ends in .gguf, nor a model: " + names);
}

fs::path path_of(const Choice & c) {
    if (c.file->type == "q8_0" && environment("SPEECH_MODEL_DIR").empty()) {
        const fs::path local = fs::path("models") / (c.model->name == "irodori-tts-v5-mf" ? "mf.gguf" : "v5.gguf");
        if (fs::exists(local) && (!fs::is_regular_file(local) || fs::file_size(local) != c.file->size))
            throw std::runtime_error("check the model file at " + local.string() + " (unexpected file size)");
        return local;
    }
    std::string folder = c.model->repository;
    folder.replace(folder.find('/'), 1, "--");
    return model_dir() / folder / c.file->sha256 / c.file->file;
}

// speech.cpp's lock beside the file, so that the two never fetch one file at once: flock() on FILE.lock, removed by its
// holder, and taken again when another process removed the one it waited on.
class FileLock {
public:
    explicit FileLock(const fs::path & file) : path_(file.string() + ".lock") {
        bool told = false;
        for (;;) {
            const int fd = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
            if (fd < 0) throw std::runtime_error("cannot open " + path_ + ": " + std::generic_category().message(errno));
            if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
                if (!told) std::fprintf(stderr, "waiting for another process that fetches or removes %s\n", file.c_str());
                told = true;
                if (flock(fd, LOCK_EX) != 0) {
                    ::close(fd);
                    throw std::runtime_error("cannot lock " + path_);
                }
            }
            struct stat held, named;
            if (fstat(fd, &held) == 0 && stat(path_.c_str(), &named) == 0 && held.st_dev == named.st_dev && held.st_ino == named.st_ino) {
                fd_ = fd;
                return;
            }
            ::close(fd);
        }
    }
    ~FileLock() {
        ::unlink(path_.c_str());
        ::close(fd_);
    }
    FileLock(const FileLock &) = delete;
    FileLock & operator=(const FileLock &) = delete;

private:
    std::string path_;
    int fd_ = -1;
};

uint64_t size_or_zero(const fs::path & p) {
    std::error_code e;
    const uintmax_t size = fs::file_size(p, e);
    return e ? 0 : (uint64_t) size;
}

std::string megabytes(uint64_t bytes) {
    return std::to_string((bytes + 500000) / 1000000) + " MB";
}

}  // namespace

fs::path model_dir() {
    const fs::path chosen = environment("SPEECH_MODEL_DIR");
    if (!chosen.empty()) {
        if (!chosen.is_absolute()) throw std::runtime_error("SPEECH_MODEL_DIR is " + chosen.string() + ", not an absolute path");
        return chosen;
    }
    const fs::path home = environment("HOME");
    if (home.empty()) throw std::runtime_error("HOME is not set, so there is no cache folder; set SPEECH_MODEL_DIR to a folder for the models");
#if defined(__APPLE__)
    return home / "Library" / "Caches" / "speech.cpp" / "models";
#else
    // The XDG Base Directory specification ignores a value that is not an absolute path.
    const fs::path xdg = environment("XDG_CACHE_HOME");
    return (xdg.is_absolute() ? xdg : home / ".cache") / "speech.cpp" / "models";
#endif
}

fs::path pull(const std::string & name) {
    const Choice c = choose(name);
    const std::string url = "https://huggingface.co/" + c.model->repository + "/resolve/" + c.model->revision + "/" + c.file->file;
    return fetch_file(path_of(c), *c.file, url);
}

fs::path fetch_file(const fs::path & path, const CatalogFile & file, const std::string & url) {
    std::error_code e;
    if (fs::is_regular_file(path, e)) return path;
    fs::create_directories(path.parent_path(), e);
    if (e) throw std::runtime_error("cannot make the folder " + path.parent_path().string() + ": " + e.message());
    const FileLock lock(path);
    // A file is renamed into place only once it is whole and checked.
    if (fs::is_regular_file(path, e)) return path;

    const fs::path part = path.string() + ".part";
    if (fs::is_symlink(part) || (fs::exists(part) && !fs::is_regular_file(part)))
        throw std::runtime_error("invalid download target " + part.string());
    if (size_or_zero(part) > file.size) fs::remove(part, e);
    const uint64_t offset = size_or_zero(part);
    std::fprintf(stderr, "fetching %s (%.2f GB) from %s\n", path.filename().c_str(), file.size / 1e9, url.c_str());
    if (offset > 0) std::fprintf(stderr, "resuming at %s of %s\n", megabytes(offset).c_str(), megabytes(file.size).c_str());
    if (offset < file.size) {
        // The system's curl, so that its certificates and proxies apply and this program links no TLS library; it
        // appends to the partial file from where it stops.
        if (!on_path("curl")) throw std::runtime_error("irodori-ane fetches models with curl, which is not on PATH; install curl, or give a model file's path");
        std::vector<std::string> args = {"curl", "--disable", "--proto", "=https", "--proto-redir", "=https", "--fail", "--location", "--silent", "--show-error", "--retry", "3", "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60",
                                         "--continue-at", std::to_string(offset), "--output", part.string(), url};
        const auto started = std::chrono::steady_clock::now();
        Finished f;
        std::thread curl([&] { f = run(args, false); });
        std::atomic<bool> running{true};
        std::thread progress([&] {
            while (running) {
                for (int tick = 0; tick < 50 && running; ++tick) std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if (!running) break;
                const uint64_t done = size_or_zero(part);
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                std::fprintf(stderr, "  %s of %s, %d%%, %.1f MB/s\n", megabytes(done).c_str(), megabytes(file.size).c_str(),
                             (int) (100 * done / file.size), (done - offset) / 1e6 / std::max(seconds, 1e-3));
            }
        });
        curl.join();
        running = false;
        progress.join();
        if (f.code != 0) {
            throw std::runtime_error("fetching " + url + " failed with curl's exit code " + std::to_string(f.code) + "; the same command resumes it");
        }
    }
    const uint64_t done = size_or_zero(part);
    if (done != file.size) {
        throw std::runtime_error("curl ended after " + std::to_string(done) + " of the file's " + std::to_string(file.size) + " bytes; the same command resumes it");
    }
    const std::string sha256 = sha256_of(part);
    if (sha256 != file.sha256) {
        fs::remove(part, e);
        throw std::runtime_error("the SHA-256 of the fetched " + file.file + " is " + sha256 + ", not " + file.sha256 + "; it was removed");
    }
    fs::rename(part, path, e);
    if (e) throw std::runtime_error("cannot rename " + part.string() + ": " + e.message());
    std::fprintf(stderr, "fetched %s and checked its SHA-256\n", path.filename().c_str());
    return path;
}

Mode parse_mode(const std::string & value) {
    if (value == "standard") return Mode::Standard;
    if (value == "high") return Mode::High;
    throw std::runtime_error("--mode must be standard or high");
}

const char * mode_name(Mode mode) { return mode == Mode::High ? "high" : "standard"; }

fs::path mode_root(Mode mode) {
    const auto root = setup_dir();
    const auto file = std::string(mode_model(mode)) + ".gguf";
    if (environment("IRODORI_MODEL_DIR").empty() && !fs::exists(root / file) && fs::is_regular_file(fs::path("models") / file))
        return "models";
    return root;
}

fs::path decoder_path_for(Mode mode, const fs::path & root) {
    const auto path = root / mode_decoder(mode);
    // A local conversion may accompany an already installed v5-mf.
    if (mode == Mode::High && environment("IRODORI_MODEL_DIR").empty() && !fs::exists(path))
        return fs::path("models") / mode_decoder(mode);
    return path;
}

bool mode_ready(Mode mode, const fs::path & root) {
    const std::string key = mode_model(mode);
    const auto decoder = decoder_path_for(mode, root);
    return fs::is_regular_file(root / (key + ".gguf")) &&
           fs::is_regular_file(root / (key + ".ane") / "manifest.json") &&
           fs::is_regular_file(decoder / "manifest.json") &&
           fs::is_directory(decoder / "decoder.mlmodelc") && fs::is_directory(decoder / "decoder_full.mlmodelc");
}

std::string model_file(const std::string & argument, bool require_ane) {
    if (argument.size() > 5 && argument.compare(argument.size() - 5, 5, ".gguf") == 0) return argument;
    std::string local = argument;
    if (local == "irodori-tts-v5-pdd2") local = "pdd2";
    if (local == "irodori-tts-v5-pdd4") local = "pdd4";
    if (local == "pdd2" || local == "pdd4") {
        const auto installed = setup_dir() / (local + ".gguf");
        const bool explicit_dir = !environment("IRODORI_MODEL_DIR").empty();
        const auto path = explicit_dir || fs::is_regular_file(installed) ? installed : fs::path("models") / (local + ".gguf");
        if (!fs::is_regular_file(path))
            throw std::runtime_error("missing " + local + "; run " + (local == "pdd2" ? "irodori-ane setup or " : "") + ".venv/bin/python tools/prepare_pdd.py --model " + local);
        return path.string();
    }
    const auto c = choose(argument);
    if (c.file->type == "q8_0") {
        const std::string key = c.model->name == "irodori-tts-v5-mf" ? "mf" : "v5";
        const std::string alias = key == "mf" ? "v5-mf" : "v5";
        const fs::path installed = setup_dir() / (key + ".gguf");
        const bool explicit_dir = !environment("IRODORI_MODEL_DIR").empty();
        if (explicit_dir || (environment("SPEECH_MODEL_DIR").empty() && fs::is_regular_file(installed))) {
            if (fs::is_regular_file(installed)) return installed.string();
            throw std::runtime_error("missing model, run irodori-ane setup --model " + alias);
        }
        if (require_ane && !fs::is_regular_file(path_of(c)))
            throw std::runtime_error("missing model, run irodori-ane setup --model " + alias);
    }
    const fs::path path = path_of(c);
    std::error_code e;
    return (fs::is_regular_file(path, e) ? path : pull(argument)).string();
}

}  // namespace irodori
