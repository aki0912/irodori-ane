#include "ane.h"
#include "codec.h"
#include <filesystem>
#include "linear.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

using namespace irodori;

static void compare(const char * name, const std::vector<float> & actual, const std::vector<float> & reference) {
    if (actual.size() != reference.size()) throw std::runtime_error("wrong output size");
    double energy = 0, error = 0;
    for (size_t i = 0; i < actual.size(); i++) {
        energy += std::pow(reference[i], 2);
        error += std::pow(reference[i] - actual[i], 2);
    }
    const double snr = 10 * std::log10(energy / error);
    std::printf("%s %.1f dB\n", name, snr);
    if (!(snr > 35)) throw std::runtime_error("Core ML output differs from the GGUF reference");
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    try {
        set_threads(2);
        Gguf model(argv[1]);
        Ane ane(model, argv[2]);
        std::puts(ane.plan().c_str());
        const Kernels kernels = select_kernels(Precision::F32);
        const int rows = ane.tile() + 3;
        std::vector<float> input(rows * model.u64("irodori-tts.dit.dim"));
        std::mt19937 rng(42);
        std::normal_distribution<float> normal;
        for (float & x : input) x = normal(rng);
        for (int i : {0, 11}) {
            Linears linears(model, kernels, Precision::F32);
            auto project = [&](const char * name, const std::vector<float> & x) {
                const std::string key = "dit.blk." + std::to_string(i) + "." + name;
                linears.add(key);
                return linears.apply(key, x, rows);
            };
            const auto outputs = ane.qkvg(i, input);
            compare("q", outputs.q, project("attn_q", input));
            compare("k", outputs.k, project("attn_k", input));
            compare("v", outputs.v, project("attn_v", input));
            compare("gate", outputs.gate, project("attn_gate", input));
            auto gate = project("ffn_gate", input);
            const auto up = project("ffn_up", input);
            kernels.swiglu(gate.data(), up.data(), gate.size());
            compare("ffn", ane.ffn(i, input), project("ffn_down", gate));
        }
        if (ane.predictions() != 8) throw std::runtime_error("unexpected tile count");
        const auto bundle = std::filesystem::canonical(argv[2]).parent_path() / "codec.ane";
        if (std::filesystem::exists(bundle)) {
            Codec cpu(model, kernels), hybrid(model, kernels, &ane);
            for (int frames : {1, 6, 7, 13, 26, 33}) {
                std::vector<float> latent(frames * cpu.latent_dim());
                for (float & x : latent) x = normal(rng);
                const auto before = ane.predictions();
                const auto whole = hybrid.decode(latent);
                compare("decoder", whole, cpu.decode(latent));
                std::vector<float> streamed;
                const auto result = hybrid.decode(latent, nullptr, [&](const float * data, int64_t n) {
                    if (n <= 0) throw std::runtime_error("empty decoder block");
                    streamed.insert(streamed.end(), data, data + n);
                });
                if (!result.empty() || streamed != whole)
                    throw std::runtime_error("streamed decoder output differs from whole output");
                if ((ane.predictions() > before) != (frames > 1))
                    throw std::runtime_error("unexpected decoder fallback");
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
