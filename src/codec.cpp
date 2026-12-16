#include "codec.h"
#include "ane.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <utility>

#include "parallel.h"
#include "stages.h"

namespace irodori {

namespace {

constexpr int kResidualUnits = 3;
constexpr int64_t kAddChunk = 1 << 16;

}  // namespace

Codec::Codec(const Gguf & model, const Kernels & kernels, Ane * ane) : ane_(ane), m_(model), k_(kernels) {
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    hop_ = (int) m_.u64("irodori-tts.codec.hop_length");
    sample_rate_ = (int) m_.u64("speech.sample_rate");
    if (ane_ && ane_->distilled()) {
        hop_ = 960;
        sample_rate_ = 24000;
        reach_ = (int)ane_->decoder_tile(0).halo;
        return;
    }
    rates_ = m_.ints("irodori-tts.codec.decoder_rates");
    int64_t product = 1;
    for (int64_t r : rates_) {
        if (r % 2 != 0) throw std::runtime_error("the decoder's rates must be even, as its transposed convolutions pad by half");
        product *= r;
    }
    if (product != hop_) throw std::runtime_error("the decoder's rates do not multiply to its hop");
    add_conv("codec.dec.in_proj");
    add_conv("codec.dec.conv_in");
    for (size_t b = 0; b < rates_.size(); b++) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        add_conv(blk + ".up");
        for (int j = 0; j < kResidualUnits; j++) {
            add_conv(blk + ".res." + std::to_string(j) + ".conv1");
            add_conv(blk + ".res." + std::to_string(j) + ".conv2");
        }
    }
    add_conv("codec.dec.conv_out");

    // From the last layer to the first, the samples beyond a frame's own that a layer's output depends on: a convolution
    // of width k and dilation d adds (k - 1) d / 2, and a transposed convolution of stride s, which gives each half of an
    // output frame from its input frame and one neighbour, turns r samples into ceil((r + s / 2) / s) input frames.
    int64_t reach = (conv("codec.dec.conv_out").k - 1) / 2;
    for (size_t b = rates_.size(); b-- > 0;) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            reach += (conv(blk + ".res." + std::to_string(j) + ".conv1").k - 1) * dilation / 2;
            reach += (conv(blk + ".res." + std::to_string(j) + ".conv2").k - 1) / 2;
        }
        reach = (reach + rates_[b] / 2 + rates_[b] - 1) / rates_[b];
    }
    reach_ = (int) (reach + (conv("codec.dec.conv_in").k - 1) / 2 + (conv("codec.dec.in_proj").k - 1) / 2);
}

void Codec::add_conv(const std::string & name) {
    const Tensor & w = m_.tensor(name + ".weight");
    if (w.ne.size() != 3) throw std::runtime_error(name + ".weight is not [in, out, k]");
    Conv & c = convs_[name];
    c.in = w.ne[0];
    c.out = w.ne[1];
    c.k = w.ne[2];
    c.bias = m_.tensor(name + ".bias").f32();
    k_.pack({w.type, w.data, c.in, c.out, c.k}, format_for(k_.precision, w.type, name + ".weight"), c.w);
}

const Codec::Conv & Codec::conv(const std::string & name) const {
    const auto it = convs_.find(name);
    if (it == convs_.end()) throw std::logic_error(name + " was not loaded");
    return it->second;
}

Snake Codec::snake(const std::string & name) const {
    return {m_.tensor(name + ".alpha").f32(), m_.tensor(name + ".inv_alpha").f32()};
}

void Codec::count_decoded(size_t block, int64_t rows, int64_t channels) const {
    const std::string prefix = "codec.dec.blk." + std::to_string(block);
    for (int j = 0; j < kResidualUnits; j++) {
        const std::string res = prefix + ".res." + std::to_string(j);
        count_macs((double) rows * channels * channels * (conv(res + ".conv1").k + conv(res + ".conv2").k));
    }
    if (block == 3) count_macs((double) rows * channels * conv("codec.dec.conv_out").k);
}

struct Codec::DecoderWindow {
    DecoderWindow * upstream;
    size_t block;
    Ane::DecoderTile tile;
    int64_t rows, channels_in, rate;
    const float * input;
    int64_t width;
    std::unique_ptr<__fp16[]> buffer;
    int64_t written = 0;

    Ane::DecoderSlice slice(int64_t offset) const { return {buffer.get(), width, offset % width}; }

    Ane::DecoderInput read(Ane & ane, int64_t from, int64_t length) {
        while (written * rate < from + length) {
            const auto start = tile.start(written, rows);
            const auto end = tile.end(start, rows);
            const Ane::DecoderInput source = upstream ? upstream->read(ane, start, tile.size) : input + start * channels_in;
            ane.decode_tile(block, source, written - start, end - written, slice(written * rate));
            written = end;
        }
        return slice(from);
    }
};

std::vector<float> Codec::decode_tail(float * x, int64_t rows, const Sink & sink, DecoderWindow * upstream) const {
    const Conv & up = conv("codec.dec.blk.2.up");
    const int64_t rate = rates_[2], final_rate = rates_[3];
    const int tail_mode = ane_->decoder_tail_mode();
    const bool fused_tail = tail_mode >= 1;
    const auto mid = ane_->decoder_tile(2);
    const auto last = fused_tail ? mid : ane_->decoder_tile(3);
    const int64_t total = rows * rate;
    const auto & final_up = conv("codec.dec.blk.3.up");
    if (up.k != rate * 2 || final_up.in != up.out || final_up.k != final_rate * 2)
        throw std::runtime_error("unexpected decoder tail dimensions");
    count_macs((double) total * 2 * up.in * up.out);
    count_decoded(2, total, up.out);
    count_macs((double) total * final_rate * 2 * final_up.in * final_up.out);
    count_decoded(3, total * final_rate, final_up.out);

    if (tail_mode == 2) {
        // Full Stage 2 (8x PixelShuffle + resblocks) + Stage 3 (2x up + resblocks + out + tanh) on ANE.
        const int64_t out_rate = rate * final_rate;
        std::vector<float> samples(sink ? mid.size * out_rate : rows * out_rate);
        for (int64_t written = 0; written < rows;) {
            const auto start = mid.start(written, rows);
            const auto end = mid.end(start, rows);
            const Ane::DecoderInput source = upstream ? upstream->read(*ane_, start, mid.size) : x + start * up.in;
            float * output = samples.data() + (sink ? 0 : written * out_rate);
            ane_->decode_tile(2, source, written - start, end - written, output);
            if (sink) sink(output, (end - written) * out_rate);
            written = end;
        }
        if (sink) return {};
        return samples;
    }

    const int64_t batch = std::min(total, (fused_tail ? 3 : 2) * mid.size);
    const size_t buf_elems = (size_t) ((batch + 4 * rate) * up.out);
    std::unique_ptr<float[]> expanded[2] = {std::unique_ptr<float[]>(new float[buf_elems]),
                                            std::unique_ptr<float[]>(new float[buf_elems])};
    std::unique_ptr<float[]> pending(fused_tail ? nullptr : new float[(mid.size + last.size) * up.out]);
    std::vector<float> samples(sink ? last.size * final_rate : total * final_rate);
    const Snake activation = snake("codec.dec.blk.2.snake");
    k_.snake(x, x, rows, up.in, activation.alpha, activation.inv_alpha);

    // Precompute the list of mid tiles and group them into CPU conv_transpose batches (first batch = 1 tile for low TTFP).
    struct TileRange { int64_t ready, start, end; };
    std::vector<TileRange> tiles;
    for (int64_t r = 0; r < total;) {
        const auto s = mid.start(r, total);
        const auto e = mid.end(s, total);
        tiles.push_back({r, s, e});
        r = e;
    }
    struct Batch { size_t first_tile, last_tile; int64_t left, right; };
    std::vector<Batch> batches;
    for (size_t i = 0; i < tiles.size();) {
        const int64_t bstart = tiles[i].start;
        const int64_t blimit = std::min(total, bstart + (i == 0 ? mid.size : batch));
        size_t j = i + 1;
        while (j < tiles.size() && tiles[j].start + mid.size <= blimit) j++;
        constexpr int64_t transpose_halo = 1;
        const int64_t left = std::max<int64_t>(0, bstart / rate - transpose_halo);
        const int64_t end_pos = tiles[j - 1].start + mid.size;
        const int64_t right = std::min(rows, (end_pos + rate - 1) / rate + transpose_halo);
        batches.push_back({i, j, left, right});
        i = j;
    }

    auto run_upsample = [&](const Batch & b, float * dst) {
        k_.conv_transpose(x + b.left * up.in, b.right - b.left, up.w, up.bias, rate, dst);
    };

    int cur = 0;
    std::future<void> prefetch;
    if (!batches.empty()) run_upsample(batches[0], expanded[cur].get());

    int64_t base = 0, written = 0;
    for (size_t bi = 0; bi < batches.size(); bi++) {
        if (bi > 0) {
            prefetch.get();
            cur ^= 1;
        }
        if (bi + 1 < batches.size()) {
            float * next_buf = expanded[cur ^ 1].get();
            const Batch next_batch = batches[bi + 1];
            prefetch = std::async(std::launch::async, [=] { run_upsample(next_batch, next_buf); });
        }
        const Batch & b = batches[bi];
        const float * cur_buf = expanded[cur].get();
        for (size_t ti = b.first_tile; ti < b.last_tile; ti++) {
            const auto & tile = tiles[ti];
            if (fused_tail) {
                float * output = samples.data() + (sink ? 0 : tile.ready * final_rate);
                ane_->decode_tile(2, cur_buf + (tile.start - b.left * rate) * up.out, tile.ready - tile.start,
                                  tile.end - tile.ready, output);
                if (sink) sink(output, (tile.end - tile.ready) * final_rate);
                continue;
            }
            ane_->decode_tile(2, cur_buf + (tile.start - b.left * rate) * up.out, tile.ready - tile.start,
                              tile.end - tile.ready, pending.get() + (tile.ready - base) * up.out);
            const int64_t ready = tile.end;
            while (written < total) {
                const auto from = last.start(written, total);
                if (from + last.size > ready) {
                    std::memmove(pending.get(), pending.get() + (from - base) * up.out,
                                 (ready - from) * up.out * sizeof(float));
                    base = from;
                    break;
                }
                const auto until = last.end(from, total);
                float * output = samples.data() + (sink ? 0 : written * final_rate);
                ane_->decode_tile(3, pending.get() + (from - base) * up.out, written - from, until - written, output);
                if (sink) sink(output, (until - written) * final_rate);
                written = until;
            }
        }
    }
    if (sink) return {};
    return samples;
}

std::vector<float> Codec::decode(const std::vector<float> & latent, const Stage & stage, const Sink & sink) const {
    if (latent.size() % latent_dim_ != 0) throw std::runtime_error("the latent is not whole frames");
    int64_t t = (int64_t) latent.size() / latent_dim_;
    if (ane_ && ane_->distilled()) {
        if (stage) throw std::invalid_argument("distilled decoder does not expose intermediate stages");
        const auto tile = ane_->decoder_tile(0);
        std::vector<float> pcm((size_t)(sink ? std::min(tile.size, t) : t) * hop_);
        for (int64_t written = 0; written < t;) {
            const int64_t start = tile.start(written, t);
            const int64_t end = t <= tile.size ? t : tile.end(start, t);
            float * output = pcm.data() + (sink ? 0 : written * hop_);
            ane_->decode_tile(0, latent.data() + start * latent_dim_, written - start, end - written,
                              output, (int)std::min(tile.size, t - start));
            if (sink) sink(output, (end - written) * hop_);
            written = end;
        }
        if (sink) return {};
        return pcm;
    }
    const Conv & in_proj = conv("codec.dec.in_proj");
    if (in_proj.in != latent_dim_) throw std::runtime_error("codec.dec.in_proj does not read the latent");
    const Conv & conv_in = conv("codec.dec.conv_in");
    const auto mid = ane_ && !stage ? ane_->decoder_tile(2).size : 0;
    const int tail_mode = ane_ && !stage ? ane_->decoder_tail_mode() : 0;
    const auto tail_min = tail_mode == 0 && ane_ && !stage ? ane_->decoder_tile(3).size : mid;
    const int64_t tail_input_rows = tail_mode == 2 ? (t * rates_[0] * rates_[1]) : (t * rates_[0] * rates_[1] * rates_[2]);
    const bool windowed = mid && tail_input_rows >= std::max(mid, tail_min);
    const bool tiled_pipeline = windowed && tail_mode == 2 &&
                              t >= ane_->decoder_tile(0).size && t * rates_[0] >= ane_->decoder_tile(1).size;
    int64_t most = t * std::max(in_proj.out, conv_in.out);
    for (size_t b = 0, s = 1; !tiled_pipeline && b < (windowed ? 2 : rates_.size()); b++) {
        s *= rates_[b];
        most = std::max(most, t * (int64_t) s * conv("codec.dec.blk." + std::to_string(b) + ".up").out);
    }
    // Each kernel writes its entire output. Only the CPU residual blocks need a third scratch buffer.
    std::unique_ptr<float[]> buffers[3];
    for (int i = 0; i < (tiled_pipeline ? 2 : 3); ++i) buffers[i].reset(new float[most]);
    float * x = buffers[0].get();
    float * a = buffers[1].get();
    float * h = buffers[2].get();
    auto run = [&](const Conv & c, const float * in, float * y) {
        count_macs((double) t * c.in * c.out * c.k);
        k_.conv1d(in, t, c.w, c.bias, 1, y);
    };
    // The snake of `in`, then the convolution; work takes the snake where the products multiply float32.
    auto snake_run = [&](const Snake & s, const Conv & c, const float * in, float * work, float * y, int64_t dilation = 1) {
        count_macs((double) t * c.in * c.out * c.k);
        k_.snake_conv1d(in, t, s, work, c.w, c.bias, dilation, y);
    };
    auto report = [&](const char * name, const float * y, int64_t c) {
        if (stage) stage(name, y, t, c);
    };

    run(in_proj, latent.data(), a);
    report("codec_in", a, in_proj.out);
    run(conv_in, a, x);
    int64_t c = conv_in.out;
    report("codec_conv_in", x, c);

    DecoderWindow windows[2];
    DecoderWindow * upstream = nullptr;
    for (size_t b = 0; b < rates_.size(); b++) {
        const std::string blk = "codec.dec.blk." + std::to_string(b);
        const Conv & up = conv(blk + ".up");
        if (up.in != c || up.k != 2 * rates_[b]) throw std::runtime_error(blk + ".up does not fit its input or its rate");
        if (windowed && b == 2) return decode_tail(x, t, sink, upstream);
        count_macs((double) t * rates_[b] * 2 * c * up.out);
        if (tiled_pipeline) {
            const auto tile = ane_->decoder_tile(b);
            // Keep one downstream input plus one upstream output so filling a tile cannot overwrite its left edge.
            const int64_t width = ane_->decoder_tile(b + 1).size + tile.size * rates_[b];
            windows[b] = {upstream, b, tile, t, c, rates_[b], x, width,
                          std::unique_ptr<__fp16[]>(new __fp16[width * up.out])};
            upstream = &windows[b];
            t *= rates_[b];
            c = up.out;
            count_decoded(b, t, c);
            continue;
        }
        const bool accelerate = ane_ && !stage;
        bool decoded = accelerate && b < 2 &&
                       ane_->decode_stage(b, x, t, c, up.out, rates_[b], a);
        if (!decoded && accelerate && b == 3 && !ane_->decoder_tail_mode())
            decoded = ane_->decode_stage(b, x, t, c, 1, rates_[b], a);
        if (!decoded) k_.snake_conv_transpose(x, t, snake(blk + ".snake"), x, up.w, up.bias, rates_[b], a);
        std::swap(x, a);
        t *= rates_[b];
        c = up.out;
        if (accelerate && b == 2 && !ane_->decoder_tail_mode() && ane_->decode_stage(b, x, t, c, c, 1, a)) {
            std::swap(x, a);
            decoded = true;
        }
        if (decoded) {
            count_decoded(b, t, c);
            if (b == 3) {
                if (sink) {
                    sink(x, t);
                    return {};
                }
                return {x, x + t};
            }
            continue;
        }
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            const std::string res = blk + ".res." + std::to_string(j);
            snake_run(snake(res + ".snake1"), conv(res + ".conv1"), x, a, h, dilation);
            snake_run(snake(res + ".snake2"), conv(res + ".conv2"), h, h, a);
            const int64_t n = t * c;
            parallel_for((n + kAddChunk - 1) / kAddChunk, [&](int64_t i) {
                for (int64_t k = i * kAddChunk; k < std::min(n, (i + 1) * kAddChunk); k++) x[k] += a[k];
            });
        }
        report(("codec_block" + std::to_string(b)).c_str(), x, c);
    }

    const Conv & out = conv("codec.dec.conv_out");
    if (out.out != 1) throw std::runtime_error("codec.dec.conv_out does not give one channel");
    std::vector<float> samples((size_t) t);
    snake_run(snake("codec.dec.out_snake"), out, x, x, samples.data());
    for (float & s : samples) s = std::tanh(s);
    if (sink) {
        sink(samples.data(), (int64_t) samples.size());
        return {};
    }
    return samples;
}

}  // namespace irodori
