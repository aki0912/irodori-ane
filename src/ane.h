#pragma once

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
    int tile() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
