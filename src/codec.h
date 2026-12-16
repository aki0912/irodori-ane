#pragma once

#include <functional>
#include <map>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"

namespace irodori {
class Ane;

/** The decoder of Semantic-DACVAE-Japanese-32dim: a latent of 25 frames a second to 48 kHz or distilled 24 kHz samples. */
class Codec {
public:
    Codec(const Gguf & model, const Kernels & kernels, Ane * ane = nullptr);

    /** Called with each stage's output, [T, C] time-major, for checks. */
    using Stage = std::function<void(const std::string & name, const float * x, int64_t t, int64_t c)>;
    using Sink = std::function<void(const float * samples, int64_t count)>;

    /** Returns frames * hop samples, or streams them to sink and returns an empty vector.
     *  Each pointer passed to sink is valid only during that call. */
    std::vector<float> decode(const std::vector<float> & latent, const Stage & stage = nullptr,
                              const Sink & sink = {}) const;

    /** The latent frames on either side of a frame that its samples depend on. */
    int reach() const { return reach_; }

    int latent_dim() const { return latent_dim_; }
    int hop() const { return hop_; }
    int sample_rate() const { return sample_rate_; }

private:
    struct Conv {
        Packed w;
        const float * bias;
        int64_t in, out, k;
    };

    void add_conv(const std::string & name);
    const Conv & conv(const std::string & name) const;
    Snake snake(const std::string & name) const;
    void count_decoded(size_t block, int64_t rows, int64_t channels) const;
    struct DecoderWindow;
    std::vector<float> decode_tail(float * x, int64_t rows, const Sink & sink, DecoderWindow * upstream) const;

    Ane * ane_;
    const Gguf & m_;
    const Kernels & k_;
    int latent_dim_, hop_, sample_rate_, reach_ = 0;
    std::vector<int64_t> rates_;
    std::map<std::string, Conv> convs_;
};

}  // namespace irodori
