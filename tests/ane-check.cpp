#include "ane.h"
#include "codec.h"
#include "dit.h"
#include <algorithm>
#include <filesystem>
#include "linear.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>

using namespace irodori;

static void compare(const char * name, const std::vector<float> & actual, const std::vector<float> & reference,
                    double min_snr = 35.0) {
    if (actual.size() != reference.size()) throw std::runtime_error("wrong output size");
    double energy = 0, error = 0;
    for (size_t i = 0; i < actual.size(); i++) {
        energy += std::pow(reference[i], 2);
        error += std::pow(reference[i] - actual[i], 2);
    }
    const double snr = 10 * std::log10(energy / error);
    std::printf("%s %.1f dB\n", name, snr);
    if (!(snr > min_snr)) throw std::runtime_error("Core ML output differs from the GGUF reference");
}

int main(int argc, char ** argv) {
    const bool check_buckets = argc == 4 && std::string(argv[3]) == "--buckets";
    if (argc != 3 && !check_buckets) return 2;
    try {
        set_threads(2);
        Gguf model(argv[1]);
        Ane ane(model, argv[2]);
        if (check_buckets && !(ane.full_dit() && ane.int8_weights()))
            throw std::runtime_error("--buckets requires a W8A16 Full DiT bundle");
        std::puts(ane.plan().c_str());
        const Kernels kernels = select_kernels(Precision::F32);
        const int rows = ane.tile() + 3;
        std::vector<float> input(rows * model.u64("irodori-tts.dit.dim"));
        std::mt19937 rng(42);
        std::normal_distribution<float> normal;
        for (float & x : input) x = normal(rng);
        if (ane.full_dit()) {
            const int frames = 37;
            const int latent_dim = (int) model.u64("irodori-tts.latent_dim");
            const int text_dim = (int) model.u64("irodori-tts.text.dim");
            std::vector<float> x_in((size_t)frames * latent_dim);
            for (float & v : x_in) v = normal(rng);
            Conditions cond;
            cond.text_tokens = 12;
            cond.text.resize((size_t)cond.text_tokens * text_dim);
            for (float & v : cond.text) v = 0.2f * normal(rng);
            Dit cpu_dit(model, kernels, nullptr);
            Dit ane_dit(model, kernels, &ane);
            auto prep = ane_dit.prepare(cond);
            std::vector<Branch> branches(1);
            if (!cpu_dit.meanflow()) {
                Branch uncond;
                uncond.text = false;
                branches.push_back(uncond);
            }
            const auto ref_v = cpu_dit.velocity(x_in, frames, 0.7f, 0.25f, prep, branches);
            const auto ane_v = ane_dit.velocity(x_in, frames, 0.7f, 0.25f, prep, branches);
            const double dit_gate = ane.int8_weights() ? 25.0 : 35.0;
            compare("dit.full", ane_v, ref_v, dit_gate);
            if (ane.predictions() != 1) throw std::runtime_error("unexpected full_dit prediction count");
            if (!cpu_dit.meanflow()) {
                std::vector<Branch> b3 = branches;
                b3.push_back(branches.front());
                const auto ref_b3 = cpu_dit.velocity(x_in, frames, 0.7f, 0.25f, prep, b3);
                const auto ane_b3 = ane_dit.velocity(x_in, frames, 0.7f, 0.25f, prep, b3);
                compare("dit.full.b3", ane_b3, ref_b3, dit_gate);
            }

            // Simulate allocator reuse by putting a new sentence in exactly the same K/V buffers.
            for (float & v : cond.text) v = -v;
            const auto next = ane_dit.prepare(cond);
            prep.generation = next.generation;
            for (size_t i = 0; i < prep.blocks.size(); ++i) {
                const auto & k = next.blocks[i].k[Dit::Prepared::Text];
                const auto & v = next.blocks[i].v[Dit::Prepared::Text];
                std::copy(k.begin(), k.end(), prep.blocks[i].k[Dit::Prepared::Text].begin());
                std::copy(v.begin(), v.end(), prep.blocks[i].v[Dit::Prepared::Text].begin());
            }
            const auto reused = ane_dit.velocity(x_in, frames, 0.7f, 0.25f, prep, branches);
            const auto fresh = ane_dit.velocity(x_in, frames, 0.7f, 0.25f, next, branches);
            if (fresh == ane_v || reused != fresh) throw std::runtime_error("stale sentence conditions");

            // 257 tokens exceed all v4 condition buckets. Both projections must run on CPU.
            cond.text_tokens = 257;
            cond.text.resize((size_t)cond.text_tokens * text_dim);
            const auto large = ane_dit.prepare(cond);
            const auto before = ane.predictions();
            const auto fallback = ane_dit.velocity(x_in, frames, 0.7f, 0.25f, large, branches);
            compare("dit.fallback", fallback, cpu_dit.velocity(x_in, frames, 0.7f, 0.25f, large, branches));
            if (ane.predictions() != before) throw std::runtime_error("unexpected fallback prediction");

            if (check_buckets) {
                // Check routing on both sides of every boundary, including the original widths.
                const bool mf = cpu_dit.meanflow();
                if (ane.tile() != (mf ? 128 : 96)) throw std::runtime_error("wrong default DiT width");
                for (int batch = 1; batch <= (int)branches.size(); ++batch) {
                    const std::vector<Branch> test_branches(branches.begin(), branches.begin() + batch);
                    const int long_width = batch == 1 ? 512 : 0;
                    int previous = 0;
                    for (int width : {64, 96, 128, 160, 192, 256, 320}) {
                        if (mf && width == 96) continue;
                        const int first = previous + 1;
                        previous = width;
                        if (ane.full_bucket_frames(batch, first, 64) != width ||
                            ane.full_bucket_frames(batch, width, 64) != width ||
                            ane.full_bucket_frames(batch, first, 65) != (first <= 256 ? 256 : long_width))
                            throw std::runtime_error("wrong DiT bucket at " + std::to_string(first));
                        if (width == 64 || width == 128 || width == 256) continue;
                        for (int length : {first, width}) {
                            std::vector<float> latent((size_t)length * latent_dim);
                            for (float & value : latent) value = normal(rng);
                            const auto reference = cpu_dit.velocity(latent, length, 0.7f, 0.25f, next, test_branches);
                            const auto predictions = ane.predictions();
                            const auto actual = ane_dit.velocity(latent, length, 0.7f, 0.25f, next, test_branches);
                            const auto name = "dit.full.b" + std::to_string(batch) + "_s" + std::to_string(width) +
                                              ".frames" + std::to_string(length);
                            compare(name.c_str(), actual, reference, dit_gate);
                            if (ane.predictions() - predictions != 1)
                                throw std::runtime_error(name + " did not use one full DiT prediction");
                        }
                    }
                    if (ane.full_bucket_frames(batch, 321, 64) != long_width)
                        throw std::runtime_error("wrong long DiT bucket");
                }
            }
        } else if (ane.fused()) {
            const int dim = (int) model.u64("irodori-tts.dit.dim");
            const int latent_dim = (int) model.u64("irodori-tts.latent_dim");
            const float eps = (float) model.f64("irodori-tts.norm_eps");
            Linears linears(model, kernels, Precision::F32);
            auto load_proj = [&](const std::string & key, const std::string & bias = "") {
                linears.add(key, bias);
            };
            auto rms = [&](std::vector<float> v) {
                for (int r = 0; r < rows; r++) {
                    float * row = v.data() + (size_t)r * dim;
                    double sq = 0;
                    for (int c = 0; c < dim; c++) sq += (double)row[c] * row[c];
                    const float inv = 1.0f / std::sqrt((float)(sq / dim) + eps);
                    for (int c = 0; c < dim; c++) row[c] *= inv;
                }
                return v;
            };
            std::vector<float> y_in(rows * dim);
            for (float & x : y_in) x = normal(rng);
            std::vector<float> ag(dim), fs(dim), fsh(dim), fg(dim), ns(dim), nsh(dim);
            for (auto * v : {&ag, &fs, &fsh, &fg, &ns, &nsh})
                for (float & x : *v) x = 0.2f * normal(rng);

            // Check qkvg_0
            for (const char * w : {"attn_q", "attn_k", "attn_v", "attn_gate"})
                load_proj(std::string("dit.blk.0.") + w);
            const auto q0 = ane.qkvg(0, input);
            compare("q0", q0.q, linears.apply("dit.blk.0.attn_q", input, rows));
            compare("k0", q0.k, linears.apply("dit.blk.0.attn_k", input, rows));
            compare("v0", q0.v, linears.apply("dit.blk.0.attn_v", input, rows));
            compare("gate0", q0.gate, linears.apply("dit.blk.0.attn_gate", input, rows));

            // Check bridge_0 against CPU FP32 reference
            for (const char * w : {"attn_o", "ffn_gate", "ffn_up", "ffn_down"})
                load_proj(std::string("dit.blk.0.") + w);
            for (const char * w : {"attn_q", "attn_k", "attn_v", "attn_gate"})
                load_proj(std::string("dit.blk.1.") + w);
            ane.begin_step(input, rows);
            const auto b0 = ane.bridge(0, y_in, ag.data(), fs.data(), fsh.data(), fg.data(), ns.data(), nsh.data());
            std::vector<float> x1 = input;
            const auto ao = linears.apply("dit.blk.0.attn_o", y_in, rows);
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dim; c++) x1[(size_t)r * dim + c] += ao[(size_t)r * dim + c] * ag[c];
            auto h_ffn = rms(x1);
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dim; c++) h_ffn[(size_t)r * dim + c] = h_ffn[(size_t)r * dim + c] * (fs[c] + 1.0f) + fsh[c];
            auto g_ref = linears.apply("dit.blk.0.ffn_gate", h_ffn, rows);
            const auto u_ref = linears.apply("dit.blk.0.ffn_up", h_ffn, rows);
            kernels.swiglu(g_ref.data(), u_ref.data(), g_ref.size());
            const auto ffn_ref = linears.apply("dit.blk.0.ffn_down", g_ref, rows);
            std::vector<float> x2 = x1;
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dim; c++) x2[(size_t)r * dim + c] += ffn_ref[(size_t)r * dim + c] * fg[c];
            auto h_next = rms(x2);
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dim; c++) h_next[(size_t)r * dim + c] = h_next[(size_t)r * dim + c] * (ns[c] + 1.0f) + nsh[c];
            compare("bridge0.q", b0.q, linears.apply("dit.blk.1.attn_q", h_next, rows));
            compare("bridge0.k", b0.k, linears.apply("dit.blk.1.attn_k", h_next, rows));
            compare("bridge0.v", b0.v, linears.apply("dit.blk.1.attn_v", h_next, rows));
            compare("bridge0.gate", b0.gate, linears.apply("dit.blk.1.attn_gate", h_next, rows));

            // Check tail_11 against CPU FP32 reference
            for (const char * w : {"attn_o", "ffn_gate", "ffn_up", "ffn_down"})
                load_proj(std::string("dit.blk.11.") + w);
            load_proj("dit.out_proj.weight", "dit.out_proj.bias");
            ane.begin_step(input, rows);
            const auto t11 = ane.tail(y_in, ag.data(), fs.data(), fsh.data(), fg.data(), latent_dim);
            x1 = input;
            const auto ao11 = linears.apply("dit.blk.11.attn_o", y_in, rows);
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dim; c++) x1[(size_t)r * dim + c] += ao11[(size_t)r * dim + c] * ag[c];
            h_ffn = rms(x1);
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dim; c++) h_ffn[(size_t)r * dim + c] = h_ffn[(size_t)r * dim + c] * (fs[c] + 1.0f) + fsh[c];
            g_ref = linears.apply("dit.blk.11.ffn_gate", h_ffn, rows);
            const auto u11 = linears.apply("dit.blk.11.ffn_up", h_ffn, rows);
            kernels.swiglu(g_ref.data(), u11.data(), g_ref.size());
            const auto ffn11 = linears.apply("dit.blk.11.ffn_down", g_ref, rows);
            x2 = x1;
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dim; c++) x2[(size_t)r * dim + c] += ffn11[(size_t)r * dim + c] * fg[c];
            auto h_out = rms(x2);
            const float * out_norm = model.tensor("dit.out_norm").f32();
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dim; c++) h_out[(size_t)r * dim + c] *= out_norm[c];
            compare("tail11.v", t11, linears.apply("dit.out_proj.weight", h_out, rows));
            if (ane.predictions() != 6) throw std::runtime_error("unexpected fused tile count");
        } else {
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
        }
        const auto bundle = std::filesystem::path(argv[2]).parent_path() / "codec.ane";
        if (std::filesystem::exists(bundle)) {
            Codec cpu(model, kernels), hybrid(model, kernels, &ane);
            for (int frames : {1, 6, 7, 13, 23, 24, 25, 26, 33, 40, 41, 57, 101, 257}) {
                std::vector<float> latent(frames * cpu.latent_dim());
                for (float & x : latent) x = normal(rng);
                const auto before = ane.predictions();
                const auto whole = hybrid.decode(latent);
                compare("decoder", whole, cpu.decode(latent), ane.decoder_int8_weights() ? 29.0 : 35.0);
                const auto before_stream = ane.predictions();
                std::vector<float> streamed;
                const auto result = hybrid.decode(latent, nullptr, [&](const float * data, int64_t n) {
                    if (n <= 0) throw std::runtime_error("empty decoder block");
                    if (streamed.empty() && frames == 101 && ane.decoder_tail_mode() == 2 &&
                        ane.decoder_tile(0).size == 24 && ane.decoder_tile(1).size == 288 &&
                        ane.predictions() - before_stream != 4)
                        throw std::runtime_error("expected two first-stage tiles, one second-stage tile and one PCM tile");
                    streamed.insert(streamed.end(), data, data + n);
                });
                if (ane.predictions() - before_stream != before_stream - before)
                    throw std::runtime_error("streaming changed the decoder prediction count");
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
