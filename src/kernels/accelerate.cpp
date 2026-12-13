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

__attribute__((target("fullfp16"))) void q8_gemm_small(const float * x, int64_t rows, const Packed & w, int64_t tap,
                                                       float * y, int64_t output_stride) {
    // Fused Q8_0 x F32 NEON GEMM for small batch sizes (TextEncoder, Duration, Prepare):
    // streams Q8_0 weights directly into registers without materializing an FP32 weight matrix.
    const int64_t blocks_per_row = w.in / kQ8Block;
    const Q8Block * base = static_cast<const Q8Block *>(w.values) + tap * w.out * blocks_per_row;
    const int64_t out_tile = 16;
    // The lambda has its own target features when built by SwiftPM for iOS.
    parallel_for((w.out + out_tile - 1) / out_tile, [&](int64_t tile) __attribute__((target("fullfp16"))) {
        const int64_t o0 = tile * out_tile;
        const int64_t o1 = std::min(w.out, o0 + out_tile);
        if (rows <= 4) {
            const float * xr0 = x + 0 * w.in;
            const float * xr1 = rows > 1 ? x + 1 * w.in : xr0;
            const float * xr2 = rows > 2 ? x + 2 * w.in : xr0;
            const float * xr3 = rows > 3 ? x + 3 * w.in : xr0;
            int64_t o = o0;
            for (; o + 2 <= o1; o += 2) {
                const Q8Block * wb0 = base + o * blocks_per_row;
                const Q8Block * wb1 = base + (o + 1) * blocks_per_row;
                float32x4_t a00 = vdupq_n_f32(0), a01 = vdupq_n_f32(0), a02 = vdupq_n_f32(0), a03 = vdupq_n_f32(0);
                float32x4_t a10 = vdupq_n_f32(0), a11 = vdupq_n_f32(0), a12 = vdupq_n_f32(0), a13 = vdupq_n_f32(0);
                for (int64_t b = 0; b < blocks_per_row; b++) {
                    float16_t s0, s1;
                    std::memcpy(&s0, &wb0[b].d, sizeof s0);
                    std::memcpy(&s1, &wb1[b].d, sizeof s1);
                    const int64_t k0 = b * kQ8Block;
                    for (int i = 0; i < kQ8Block; i += 16) {
                        const int8x16_t q0 = vld1q_s8(wb0[b].q + i);
                        const int8x16_t q1 = vld1q_s8(wb1[b].q + i);
                        const float16x8_t w0_lo = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q0))), s0);
                        const float16x8_t w0_hi = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q0))), s0);
                        const float16x8_t w1_lo = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q1))), s1);
                        const float16x8_t w1_hi = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q1))), s1);
                        const float32x4_t f0[4] = {
                            vcvt_f32_f16(vget_low_f16(w0_lo)), vcvt_f32_f16(vget_high_f16(w0_lo)),
                            vcvt_f32_f16(vget_low_f16(w0_hi)), vcvt_f32_f16(vget_high_f16(w0_hi)),
                        };
                        const float32x4_t f1[4] = {
                            vcvt_f32_f16(vget_low_f16(w1_lo)), vcvt_f32_f16(vget_high_f16(w1_lo)),
                            vcvt_f32_f16(vget_low_f16(w1_hi)), vcvt_f32_f16(vget_high_f16(w1_hi)),
                        };
                        for (int j = 0; j < 4; j++) {
                            const int64_t idx = k0 + i + j * 4;
                            const float32x4_t x0v = vld1q_f32(xr0 + idx);
                            a00 = vfmaq_f32(a00, x0v, f0[j]);
                            a10 = vfmaq_f32(a10, x0v, f1[j]);
                            if (rows > 1) {
                                const float32x4_t x1v = vld1q_f32(xr1 + idx);
                                a01 = vfmaq_f32(a01, x1v, f0[j]);
                                a11 = vfmaq_f32(a11, x1v, f1[j]);
                            }
                            if (rows > 2) {
                                const float32x4_t x2v = vld1q_f32(xr2 + idx);
                                a02 = vfmaq_f32(a02, x2v, f0[j]);
                                a12 = vfmaq_f32(a12, x2v, f1[j]);
                            }
                            if (rows > 3) {
                                const float32x4_t x3v = vld1q_f32(xr3 + idx);
                                a03 = vfmaq_f32(a03, x3v, f0[j]);
                                a13 = vfmaq_f32(a13, x3v, f1[j]);
                            }
                        }
                    }
                }
                y[0 * output_stride + o + 0] += vaddvq_f32(a00);
                y[0 * output_stride + o + 1] += vaddvq_f32(a10);
                if (rows > 1) { y[1 * output_stride + o + 0] += vaddvq_f32(a01); y[1 * output_stride + o + 1] += vaddvq_f32(a11); }
                if (rows > 2) { y[2 * output_stride + o + 0] += vaddvq_f32(a02); y[2 * output_stride + o + 1] += vaddvq_f32(a12); }
                if (rows > 3) { y[3 * output_stride + o + 0] += vaddvq_f32(a03); y[3 * output_stride + o + 1] += vaddvq_f32(a13); }
            }
            for (; o < o1; o++) {
                const Q8Block * wb0 = base + o * blocks_per_row;
                float32x4_t a00 = vdupq_n_f32(0), a01 = vdupq_n_f32(0), a02 = vdupq_n_f32(0), a03 = vdupq_n_f32(0);
                for (int64_t b = 0; b < blocks_per_row; b++) {
                    float16_t s0;
                    std::memcpy(&s0, &wb0[b].d, sizeof s0);
                    const int64_t k0 = b * kQ8Block;
                    for (int i = 0; i < kQ8Block; i += 16) {
                        const int8x16_t q0 = vld1q_s8(wb0[b].q + i);
                        const float16x8_t w0_lo = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q0))), s0);
                        const float16x8_t w0_hi = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q0))), s0);
                        const float32x4_t f0[4] = {
                            vcvt_f32_f16(vget_low_f16(w0_lo)), vcvt_f32_f16(vget_high_f16(w0_lo)),
                            vcvt_f32_f16(vget_low_f16(w0_hi)), vcvt_f32_f16(vget_high_f16(w0_hi)),
                        };
                        for (int j = 0; j < 4; j++) {
                            const int64_t idx = k0 + i + j * 4;
                            a00 = vfmaq_f32(a00, vld1q_f32(xr0 + idx), f0[j]);
                            if (rows > 1) a01 = vfmaq_f32(a01, vld1q_f32(xr1 + idx), f0[j]);
                            if (rows > 2) a02 = vfmaq_f32(a02, vld1q_f32(xr2 + idx), f0[j]);
                            if (rows > 3) a03 = vfmaq_f32(a03, vld1q_f32(xr3 + idx), f0[j]);
                        }
                    }
                }
                y[0 * output_stride + o] += vaddvq_f32(a00);
                if (rows > 1) y[1 * output_stride + o] += vaddvq_f32(a01);
                if (rows > 2) y[2 * output_stride + o] += vaddvq_f32(a02);
                if (rows > 3) y[3 * output_stride + o] += vaddvq_f32(a03);
            }
            return;
        }
        // 8 input rows per output row to cut weight memory reads in half for 5..32 tokens.
        for (int64_t r0 = 0; r0 < rows; r0 += 8) {
            const int64_t nr = std::min<int64_t>(8, rows - r0);
            const float * xr[8];
            for (int r = 0; r < 8; r++) xr[r] = r < nr ? x + (r0 + r) * w.in : x + r0 * w.in;
            for (int64_t o = o0; o < o1; o++) {
                const Q8Block * wb = base + o * blocks_per_row;
                float32x4_t acc[8];
                for (int r = 0; r < 8; r++) acc[r] = vdupq_n_f32(0);
                for (int64_t b = 0; b < blocks_per_row; b++) {
                    float16_t s0;
                    std::memcpy(&s0, &wb[b].d, sizeof s0);
                    const int64_t k0 = b * kQ8Block;
                    for (int i = 0; i < kQ8Block; i += 16) {
                        const int8x16_t q0 = vld1q_s8(wb[b].q + i);
                        const float16x8_t w0_lo = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_low_s8(q0))), s0);
                        const float16x8_t w0_hi = vmulq_n_f16(vcvtq_f16_s16(vmovl_s8(vget_high_s8(q0))), s0);
                        const float32x4_t f0[4] = {
                            vcvt_f32_f16(vget_low_f16(w0_lo)), vcvt_f32_f16(vget_high_f16(w0_lo)),
                            vcvt_f32_f16(vget_low_f16(w0_hi)), vcvt_f32_f16(vget_high_f16(w0_hi)),
                        };
                        for (int j = 0; j < 4; j++) {
                            const int64_t idx = k0 + i + j * 4;
                            const float32x4_t fv = f0[j];
                            if (nr == 8) {
                                acc[0] = vfmaq_f32(acc[0], vld1q_f32(xr[0] + idx), fv);
                                acc[1] = vfmaq_f32(acc[1], vld1q_f32(xr[1] + idx), fv);
                                acc[2] = vfmaq_f32(acc[2], vld1q_f32(xr[2] + idx), fv);
                                acc[3] = vfmaq_f32(acc[3], vld1q_f32(xr[3] + idx), fv);
                                acc[4] = vfmaq_f32(acc[4], vld1q_f32(xr[4] + idx), fv);
                                acc[5] = vfmaq_f32(acc[5], vld1q_f32(xr[5] + idx), fv);
                                acc[6] = vfmaq_f32(acc[6], vld1q_f32(xr[6] + idx), fv);
                                acc[7] = vfmaq_f32(acc[7], vld1q_f32(xr[7] + idx), fv);
                            } else {
                                for (int r = 0; r < nr; r++) acc[r] = vfmaq_f32(acc[r], vld1q_f32(xr[r] + idx), fv);
                            }
                        }
                    }
                }
                for (int r = 0; r < nr; r++) y[(r0 + r) * output_stride + o] += vaddvq_f32(acc[r]);
            }
        }
    });
}

void product(const float * x, int64_t rows, const Packed & w, int64_t tap, float * y, int64_t output_stride) {
    if (rows <= 0) return;
    if (w.source_type == DType::F32) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) rows, (int) w.out, (int) w.in,
                    1, x, (int) w.in, static_cast<const float *>(w.values) + tap * w.out * w.in,
                    (int) w.in, 1, y, (int) output_stride);
        return;
    }
    if (w.source_type == DType::Q8_0 && rows <= 32 && (w.in % kQ8Block) == 0 && !in_parallel()) {
        q8_gemm_small(x, rows, w, tap, y, output_stride);
        return;
    }
    const size_t needed = (size_t) (std::min(w.out, kOutputTile) * std::min(w.in, kInputTile));
    thread_local std::vector<float> weights;
    if (weights.size() < needed) weights.resize(needed);
    for (int64_t o = 0; o < w.out; o += kOutputTile) {
        const int64_t outputs = std::min(kOutputTile, w.out - o);
        for (int64_t c = 0; c < w.in; c += kInputTile) {
            const int64_t channels = std::min(kInputTile, w.in - c);
            float * w_dst = weights.data();
            for (int64_t j = 0; j < outputs; j++) {
                const int64_t at = (tap * w.out + o + j) * w.in + c;
                read_values(w, at, channels, w_dst + j * channels);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) rows, (int) outputs, (int) channels,
                        1, x + c, (int) w.in, w_dst, (int) channels, 1, y + o, (int) output_stride);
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

void attention_segments(const float * q, int64_t queries, const AttentionSegment * segments, int64_t num_segments,
                        int64_t heads, int64_t dim, float scale, float * y) {
    if (queries <= 0) return;
    int64_t keys = 0;
    for (int64_t s = 0; s < num_segments; s++) keys += segments[s].rows;
    if (keys <= 0) throw std::logic_error("attention needs at least one key");
    const int64_t width = heads * dim;
    const int64_t tile = std::max<int64_t>(1, std::min<int64_t>(32, 262144 / keys));
    parallel_for(heads, [&](int64_t h) {
        thread_local std::vector<float> scores;
        const size_t need = (size_t) (tile * keys);
        if (scores.size() < need) scores.resize(need);
        for (int64_t start = 0; start < queries; start += tile) {
            const int64_t rows = std::min(tile, queries - start);
            const float * q_ptr = q + start * width + h * dim;
            int64_t col = 0;
            for (int64_t seg = 0; seg < num_segments; seg++) {
                const int64_t n = segments[seg].rows;
                if (n <= 0) continue;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int) rows, (int) n, (int) dim,
                            scale * segments[seg].scale, q_ptr, (int) width,
                            segments[seg].k + h * dim, (int) width,
                            0.0f, scores.data() + col, (int) keys);
                col += n;
            }
            for (int64_t r = 0; r < rows; r++) {
                float * s = scores.data() + r * keys;
                float maximum = 0;
                vDSP_maxv(s, 1, &maximum, (vDSP_Length) keys);
                const float neg_max = -maximum;
                vDSP_vsadd(s, 1, &neg_max, s, 1, (vDSP_Length) keys);
                const int n_keys = (int) keys;
                vvexpf(s, s, &n_keys);
                float sum = 0;
                vDSP_sve(s, 1, &sum, (vDSP_Length) keys);
                const float inverse = 1.0f / sum;
                vDSP_vsmul(s, 1, &inverse, s, 1, (vDSP_Length) keys);
            }
            float * y_ptr = y + start * width + h * dim;
            col = 0;
            bool first = true;
            for (int64_t seg = 0; seg < num_segments; seg++) {
                const int64_t n = segments[seg].rows;
                if (n <= 0) continue;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int) rows, (int) dim, (int) n,
                            segments[seg].scale, scores.data() + col, (int) keys,
                            segments[seg].v + h * dim, (int) width,
                            first ? 0.0f : 1.0f, y_ptr, (int) width);
                col += n;
                first = false;
            }
        }
    });
}

void attention(const float * q, int64_t queries, const float * k, const float * v, int64_t keys,
               int64_t heads, int64_t dim, float scale, float * y) {
    const AttentionSegment seg{k, v, keys, 1.0f};
    attention_segments(q, queries, &seg, 1, heads, dim, scale, y);
}

void sigmoid_gate(float * y, const float * g, int64_t n) {
    constexpr int64_t block = 4096;
    parallel_for((n + block - 1) / block, [&](int64_t i) {
        const int64_t lo = i * block;
        const int64_t len = std::min(block, n - lo);
        float tmp[block];
        vDSP_vneg(g + lo, 1, tmp, 1, (vDSP_Length) len);
        const int cnt = (int) len;
        vvexpf(tmp, tmp, &cnt);
        const float one = 1.0f;
        vDSP_vsadd(tmp, 1, &one, tmp, 1, (vDSP_Length) len);
        vDSP_vdiv(tmp, 1, y + lo, 1, y + lo, 1, (vDSP_Length) len);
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
        result.attention_segments = attention_segments;
        result.sigmoid_gate = sigmoid_gate;
        return result;
    }();
    return k;
}

}
