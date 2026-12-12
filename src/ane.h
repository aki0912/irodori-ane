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
    bool decode_stage(std::size_t index, const float * x, int64_t rows, int64_t channels_in, int64_t channels_out,
                       int64_t rate, float * y);
    int tile() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
