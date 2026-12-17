// Compile against either CPU runtime to time the same text-to-PCM call.
#include "synthesizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace irodori;

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: bench-cpu MODEL.gguf\n");
        return 2;
    }
    try {
        set_threads(12);
        Gguf file(argv[1]);
        const char * why = nullptr;
        auto kernels = select_kernels(Precision::F32, &why);
        Synthesizer synth(file, kernels);
        Request req;
        req.seed = 42;
        req.text = "おはようございます。今日はいい天気ですね。";
        std::printf("%s, %d threads, %d steps, %d Hz, seed 42\n", why ? why : "CPU", threads(),
                    synth.default_steps(), synth.sample_rate());
        std::fflush(stdout);

        std::vector<double> times;
        double duration = 0;
        for (int i = 0; i <= 5; ++i) {
            auto start = std::chrono::steady_clock::now();
            auto result = synth.synthesize(req, {});
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            double energy = 0;
            for (float v : result.samples) energy += v * v;
            if (!std::isfinite(energy) || energy < 1e-6) throw std::runtime_error("invalid or silent audio");
            duration = double(result.samples.size()) / synth.sample_rate();
            if (duration != 3.64) throw std::runtime_error("unexpected audio length for the standard text");
            std::printf("%s %d: %.6f s, %.2f s audio, sampler %.6f s, decoder %.6f s\n",
                        i ? "run" : "warmup", i, elapsed, duration, result.sampling_seconds, result.codec_seconds);
            std::fflush(stdout);
            if (i) times.push_back(elapsed);
        }
        std::sort(times.begin(), times.end());
        double median = times[times.size() / 2];
        std::printf("median %.6f s, RTFx %.3f\n", median, duration / median);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
