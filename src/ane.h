#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace irodori {
class Gguf;

struct Qkvg {
    std::vector<float> q, k, v, gate;
};

class Ane {
public:
    Ane(const Gguf & model, const std::string & directory);
    ~Ane();

    Qkvg qkvg(int block, const std::vector<float> & x);
    std::vector<float> ffn(int block, const std::vector<float> & x);
    uint64_t predictions() const;
    std::string plan() const;
    struct DecoderTile {
        int64_t size, halo;
        int64_t start(int64_t written, int64_t rows) const;
        int64_t end(int64_t start, int64_t rows) const;
    };
    DecoderTile decoder_tile(std::size_t index) const;
    void decode_tile(std::size_t index, const float * x, int64_t skip, int64_t count, float * y);
    bool decode_stage(std::size_t index, const float * x, int64_t rows, int64_t channels_in, int64_t channels_out,
                       int64_t rate, float * y);
    int tile() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
