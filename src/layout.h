#pragma once

#include <algorithm>
#include <arm_neon.h>
#include <cstddef>

namespace irodori {

inline void transpose(float32x4_t (&a)[4]) {
    const auto ab = vtrnq_f32(a[0], a[1]);
    const auto cd = vtrnq_f32(a[2], a[3]);
    a[0] = vcombine_f32(vget_low_f32(ab.val[0]), vget_low_f32(cd.val[0]));
    a[1] = vcombine_f32(vget_low_f32(ab.val[1]), vget_low_f32(cd.val[1]));
    a[2] = vcombine_f32(vget_high_f32(ab.val[0]), vget_high_f32(cd.val[0]));
    a[3] = vcombine_f32(vget_high_f32(ab.val[1]), vget_high_f32(cd.val[1]));
}

inline void pack_tile(const float * src, __fp16 * dst, int n, int dim, int tile, int dc, int dr) {
    for (int c = 0; c < dim; c += 4) {
        int r = 0;
        if (dr == 1) {
            for (; r + 4 <= n; r += 4) {
                float32x4_t a[4];
                for (int i = 0; i < 4; i++) a[i] = vld1q_f32(src + (r + i) * dim + c);
                transpose(a);
                for (int i = 0; i < 4; i++) vst1_f16(dst + (c + i) * dc + r, vcvt_f16_f32(a[i]));
            }
        }
        for (int i = 0; i < 4; i++) {
            auto column = dst + (c + i) * dc;
            for (int j = r; j < n; j++) column[j * dr] = src[j * dim + c + i];
            if (dr == 1) std::fill(column + n, column + tile, 0);
            else for (int j = n; j < tile; j++) column[j * dr] = 0;
        }
    }
}

inline void unpack_tile(const __fp16 * src, float * dst, int n, int dim, int dc, int dr) {
    for (int c = 0; c < dim; c += 4) {
        int r = 0;
        if (dr == 1) {
            for (; r + 4 <= n; r += 4) {
                float32x4_t a[4];
                for (int i = 0; i < 4; i++) a[i] = vcvt_f32_f16(vld1_f16(src + (c + i) * dc + r));
                transpose(a);
                for (int i = 0; i < 4; i++) vst1q_f32(dst + (r + i) * dim + c, a[i]);
            }
        }
        for (; r < n; r++)
            for (int i = 0; i < 4; i++) dst[r * dim + c + i] = src[(c + i) * dc + r * dr];
    }
}
}
