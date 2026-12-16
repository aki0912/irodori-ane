#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <variant>
#include <vector>

namespace irodori {
class Gguf;

struct Qkvg {
    std::vector<float> q, k, v, gate;
};

class Ane {
public:
    // An optional v5-mf or PDD2 decoder bundle replaces only the waveform decoder.
    Ane(const Gguf & model, const std::string & directory, const std::string & decoder_directory = {},
        int mode_width = 0);
    ~Ane();

    Qkvg qkvg(int block, const std::vector<float> & x);
    std::vector<float> ffn(int block, const std::vector<float> & x);
    bool fused() const;
    bool full_dit() const;
    void preload_dit(int max_branches, const std::function<bool()> & should_cancel);
    bool int8_weights() const;
    bool decoder_int8_weights() const;
    bool distilled() const;
    struct FullCond {
        const float * k;  // [tokens, dim] for one block
        const float * v;  // [tokens, dim] for one block
        int64_t tokens;
        float scale;
    };
    // Returns true if handled on ANE, false if dimensions exceed buckets (caller falls back to CPU).
    bool full_step(const float * x_in, int64_t frames, int64_t latent_dim, int64_t nb, uint64_t generation,
                   const std::vector<std::vector<std::vector<FullCond>>> & conds,  // [layers][branch][segs]
                   const float * cos_t, const float * sin_t,                       // [frames, head_dim/2]
                   const std::vector<const float *> & mods,                        // [layers * 6], each [dim]
                   std::vector<float> & v_out);
    void begin_step(const std::vector<float> & x, int rows);
    Qkvg bridge(int block, const std::vector<float> & y,
                const float * attn_gate, const float * ffn_scale, const float * ffn_shift,
                const float * ffn_gate, const float * next_scale, const float * next_shift);
    std::vector<float> tail(const std::vector<float> & y,
                            const float * attn_gate, const float * ffn_scale, const float * ffn_shift,
                            const float * ffn_gate, int latent_dim);
    uint64_t predictions() const;
    std::string plan() const;
    struct DecoderTile {
        int64_t size, halo;
        int64_t start(int64_t written, int64_t rows) const;
        int64_t end(int64_t start, int64_t rows) const;
    };
    DecoderTile decoder_tile(std::size_t index) const;
    int decoder_tail_mode() const;  // 0: separate (v2), 1: fused res2+3 (v3), 2: full Stage 2+3 on ANE (v4)
    // FP16 intermediate channels in a circular buffer. The external input and PCM stay time-major floats.
    struct DecoderSlice {
        __fp16 * data;
        int64_t width, offset;
        int64_t contiguous(int64_t count) const;
    };
    using DecoderInput = std::variant<const float *, DecoderSlice>;
    using DecoderOutput = std::variant<float *, DecoderSlice>;
    void decode_tile(std::size_t index, DecoderInput x, int64_t skip, int64_t count, DecoderOutput y, int valid_frames = 0);
    bool decode_stage(std::size_t index, const float * x, int64_t rows, int64_t channels_in, int64_t channels_out,
                       int64_t rate, float * y);
    int tile() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
