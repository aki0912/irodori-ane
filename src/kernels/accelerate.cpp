#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "kernels.h"
#include "parallel.h"

namespace irodori {
namespace {

constexpr int64_t kOutputTile = 128;
constexpr int64_t kInputTile = 2048;

void pack(const Source & w, Format format, Packed & p) {
    if (format != Format::F32 && format != Format::F16) throw std::logic_error("Accelerate takes f32 precision");
    p = Packed{};
    p.format = format;
    p.source_type = w.type;
    p.in = w.in;
    p.out = w.out;
    p.k = w.k;
    p.values = w.data;
}

__attribute__((target("fullfp16"))) void dequantize(const Q8Block & block, float * output) {
    float16_t scale;
    std::memcpy(&scale, &block.d, sizeof scale);
    for (int i = 0; i < kQ8Block; i += 16) {
        const int8x16_t bytes = vld1q_s8(block.q + i);
        const float16x8_t low = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(bytes))), scale);
        const float16x8_t high = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(bytes))), scale);
        vst1q_f32(output + i, vcvt_f32_f16(vget_low_f16(low)));
        vst1q_f32(output + i + 4, vcvt_f32_f16(vget_high_f16(low)));
        vst1q_f32(output + i + 8, vcvt_f32_f16(vget_low_f16(high)));
        vst1q_f32(output + i + 12, vcvt_f32_f16(vget_high_f16(high)));
    }
}

void read_values(const Packed & w, int64_t first, int64_t count, float * output) {
    if (w.source_type == DType::F16) {
        const uint16_t * source = static_cast<const uint16_t *>(w.values) + first;
        int64_t i = 0;
        for (; i + 8 <= count; i += 8) {
            const float16x8_t values = vreinterpretq_f16_u16(vld1q_u16(source + i));
            vst1q_f32(output + i, vcvt_f32_f16(vget_low_f16(values)));
            vst1q_f32(output + i + 4, vcvt_f32_f16(vget_high_f16(values)));
        }
        for (; i < count; i++) {
            float16_t value;
            std::memcpy(&value, source + i, sizeof value);
            output[i] = (float) value;
        }
        return;
    }
    const Q8Block * blocks = static_cast<const Q8Block *>(w.values);
    while (count > 0) {
        const int64_t offset = first % kQ8Block;
        const int64_t take = std::min(count, kQ8Block - offset);
        if (offset == 0 && take == kQ8Block) {
            dequantize(blocks[first / kQ8Block], output);
        } else {
            float values[kQ8Block];
            dequantize(blocks[first / kQ8Block], values);
            std::copy(values + offset, values + offset + take, output);
        }
        first += take;
        count -= take;
        output += take;
    }
}

void product(const float * x, int64_t rows, const Packed & w, int64_t tap, float * y, int64_t output_stride) {
    if (rows <= 0) return;
    if (w.source_type == DType::F32) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) rows, (int) w.out, (int) w.in,
                    1, x, (int) w.in, static_cast<const float *>(w.values) + tap * w.out * w.in,
                    (int) w.in, 1, y, (int) output_stride);
        return;
    }
    std::vector<float> weights((size_t) (std::min(w.out, kOutputTile) * std::min(w.in, kInputTile)));
    for (int64_t o = 0; o < w.out; o += kOutputTile) {
        const int64_t outputs = std::min(kOutputTile, w.out - o);
        for (int64_t c = 0; c < w.in; c += kInputTile) {
            const int64_t channels = std::min(kInputTile, w.in - c);
            for (int64_t j = 0; j < outputs; j++) {
                const int64_t at = (tap * w.out + o + j) * w.in + c;
                read_values(w, at, channels, weights.data() + j * channels);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) rows, (int) outputs, (int) channels,
                        1, x + c, (int) w.in, weights.data(), (int) channels, 1, y + o, (int) output_stride);
        }
    }
}

void fill_bias(float * y, int64_t rows, const float * bias, int64_t channels) {
    for (int64_t r = 0; r < rows; r++) std::copy(bias, bias + channels, y + r * channels);
}

void conv1d(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    fill_bias(y, t, bias, w.out);
    const int64_t pad = (w.k - 1) * dilation / 2;
    for (int64_t tap = 0; tap < w.k; tap++) {
        const int64_t shift = tap * dilation - pad;
        const int64_t first = std::max<int64_t>(0, -shift), end = std::min(t, t - shift);
        if (first < end) product(x + (first + shift) * w.in, end - first, w, tap, y + first * w.out, w.out);
    }
}

void conv_transpose(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) {
    const int64_t samples = t * stride, pad = stride / 2;
    fill_bias(y, samples, bias, w.out);
    for (int64_t tap = 0; tap < w.k; tap++) {
        const int64_t first = tap < pad ? (pad - tap + stride - 1) / stride : 0;
        const int64_t end = std::min(t, (samples + pad - tap + stride - 1) / stride);
        if (first < end) product(x + first * w.in, end - first, w, tap,
                                  y + (first * stride + tap - pad) * w.out, stride * w.out);
    }
}

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inverse) {
    if (c <= 0) return;
    const int64_t rows = std::max<int64_t>(1, 16384 / c);
    parallel_for((t + rows - 1) / rows, [&](int64_t block) {
        const int64_t start = block * rows;
        const int64_t end = std::min(t, start + rows);
        std::vector<float> wave((size_t) ((end - start) * c));
        for (int64_t r = start; r < end; r++) {
            const float * input = x + r * c;
            float * values = wave.data() + (r - start) * c;
            for (int64_t i = 0; i < c; i++) values[i] = input[i] * alpha[i];
        }
        const int n = (int) wave.size();
        vvsinf(wave.data(), wave.data(), &n);
        for (int64_t r = start; r < end; r++) {
            const float * input = x + r * c;
            const float * values = wave.data() + (r - start) * c;
            float * output = y + r * c;
            for (int64_t i = 0; i < c; i++) output[i] = input[i] + values[i] * values[i] * inverse[i];
        }
    });
}

void snake_conv1d(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                  int64_t dilation, float * y) {
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    conv1d(work, t, w, bias, dilation, y);
}

void snake_conv_transpose(const float * x, int64_t t, const Snake & s, float * work, const Packed & w,
                          const float * bias, int64_t stride, float * y) {
    snake(x, work, t, w.in, s.alpha, s.inv_alpha);
    conv_transpose(work, t, w, bias, stride, y);
}

void attention(const float * q, int64_t queries, const float * k, const float * v, int64_t keys,
               int64_t heads, int64_t dim, float scale, float * y) {
    if (queries <= 0) return;
    if (keys <= 0) throw std::logic_error("attention needs at least one key");
    const int64_t width = heads * dim;
    const int64_t tile = std::max<int64_t>(1, std::min<int64_t>(32, 262144 / keys));
    parallel_for(heads, [&](int64_t h) {
        std::vector<float> scores((size_t) (tile * keys));
        for (int64_t start = 0; start < queries; start += tile) {
            const int64_t rows = std::min(tile, queries - start);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) rows, (int) keys, (int) dim,
                        scale, q + start * width + h * dim, (int) width, k + h * dim, (int) width,
                        0, scores.data(), (int) keys);
            for (int64_t r = 0; r < rows; r++) {
                float * s = scores.data() + r * keys;
                const float maximum = *std::max_element(s, s + keys);
                double sum = 0;
                for (int64_t i = 0; i < keys; i++) sum += (s[i] = std::exp(s[i] - maximum));
                const float inverse = (float) (1.0 / sum);
                for (int64_t i = 0; i < keys; i++) s[i] *= inverse;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int) rows, (int) dim, (int) keys,
                        1, scores.data(), (int) keys, v + h * dim, (int) width,
                        0, y + start * width + h * dim, (int) width);
        }
    });
}

void sigmoid_gate(float * y, const float * g, int64_t n) {
    constexpr int block = 4096;
    parallel_for((n + block - 1) / block, [&](int64_t i) {
        for (int64_t j = i * block; j < std::min(n, (i + 1) * block); j++)
            y[j] *= 1.0f / (1.0f + std::exp(-g[j]));
    });
}

}

const Kernels & accelerate_kernels() {
    static const Kernels k = [] {
        Kernels result = plain_kernels();
        result.name = "accelerate";
        result.pack = pack;
        result.conv1d = conv1d;
        result.conv_transpose = conv_transpose;
        result.snake = snake;
        result.snake_conv1d = snake_conv1d;
        result.snake_conv_transpose = snake_conv_transpose;
        result.attention = attention;
        result.sigmoid_gate = sigmoid_gate;
        return result;
    }();
    return k;
}

}
