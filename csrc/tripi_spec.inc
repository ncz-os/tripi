// TriPi v4 Phase 10: Native MXFP4 (type 39), FP8 (E4M3 / E5M2) Unpacking, & Speculative Tree Validation
#ifndef TRIPI_SPEC_INC
#define TRIPI_SPEC_INC

#include "tripi_v4.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>

// Exact OCP MXFP4 doubled E2M1 table: real value = kvalues_mxfp4[nibble] * 0.5f * 2^(e - 127)
static const int8_t V4_KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

// Convert E8M0 shared exponent to half-scale float (2^(e - 128)), exact match to ggml e8m0_to_fp32_half
static inline float v4_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x == 255u) {
        return 0.0f; // Guard NaN exponent safely
    } else if (x < 2u) {
        bits = 0x00200000u << x; // x=0 -> 2^-128, x=1 -> 2^-127
    } else {
        bits = ((uint32_t)(x - 1u)) << 23; // 2^(x - 128)
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

int tripi_v4_mxfp4_dequant_row(const uint8_t *src, int K, float *dst) {
    if (!src || !dst || K <= 0 || (K % 32) != 0) return TRIPI_EINVAL;
    const int nb = K / 32;
    const int8x16_t lut = vld1q_s8(V4_KVALUES_MXFP4);
    const uint8x16_t mask = vdupq_n_u8(0x0F);

    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * 17u;
        const float d = v4_e8m0_to_fp32_half(blk[0]);
        const float32x4_t vd = vdupq_n_f32(d);
        uint8x16_t raw = vld1q_u8(blk + 1);
        int8x16_t lo8 = vqtbl1q_s8(lut, vandq_u8(raw, mask));
        int8x16_t hi8 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));

        float *o = dst + (size_t)b * 32u;
        int16x8_t l0 = vmovl_s8(vget_low_s8(lo8)),  l1 = vmovl_s8(vget_high_s8(lo8));
        int16x8_t h0 = vmovl_s8(vget_low_s8(hi8)),  h1 = vmovl_s8(vget_high_s8(hi8));
        vst1q_f32(o +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  vd));
        vst1q_f32(o +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), vd));
        vst1q_f32(o +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  vd));
        vst1q_f32(o + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), vd));
        vst1q_f32(o + 16, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  vd));
        vst1q_f32(o + 20, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), vd));
        vst1q_f32(o + 24, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  vd));
        vst1q_f32(o + 28, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), vd));
    }
    return TRIPI_OK;
}

float tripi_v4_mxfp4_dot_f32(const uint8_t *src, const float *x, int K) {
    if (!src || !x || K <= 0 || (K % 32) != 0) return 0.0f;
    const int nb = K / 32;
    const int8x16_t lut = vld1q_s8(V4_KVALUES_MXFP4);
    const uint8x16_t mask = vdupq_n_u8(0x0F);
    float total = 0.0f;

    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = src + (size_t)b * 17u;
        const float d = v4_e8m0_to_fp32_half(blk[0]);
        uint8x16_t raw = vld1q_u8(blk + 1);
        int8x16_t lo8 = vqtbl1q_s8(lut, vandq_u8(raw, mask));
        int8x16_t hi8 = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4));
        const float *xb = x + (size_t)b * 32u;

        int16x8_t l0 = vmovl_s8(vget_low_s8(lo8)),  l1 = vmovl_s8(vget_high_s8(lo8));
        int16x8_t h0 = vmovl_s8(vget_low_s8(hi8)),  h1 = vmovl_s8(vget_high_s8(hi8));
        float32x4_t a0 = vmulq_f32(vld1q_f32(xb +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))));
        float32x4_t a1 = vmulq_f32(vld1q_f32(xb +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))));
        a0 = vfmaq_f32(a0, vld1q_f32(xb +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))));
        a1 = vfmaq_f32(a1, vld1q_f32(xb + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))));
        a0 = vfmaq_f32(a0, vld1q_f32(xb + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))));
        a1 = vfmaq_f32(a1, vld1q_f32(xb + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))));
        a0 = vfmaq_f32(a0, vld1q_f32(xb + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))));
        a1 = vfmaq_f32(a1, vld1q_f32(xb + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))));
        total += d * vaddvq_f32(vaddq_f32(a0, a1));
    }
    return total;
}

// Phase 10.3: Explicit FP8 E4M3 (OCP E4M3FN) and FP8 E5M2 Software Unpacking
static float V4_FP8_E4M3_LUT[256];
static float V4_FP8_E5M2_LUT[256];
static int   V4_FP8_LUTS_READY = 0;

static void v4_init_fp8_luts(void) {
    if (V4_FP8_LUTS_READY) return;
    for (int v = 0; v < 256; v++) {
        // E4M3FN: 1 sign, 4 exp (bias 7), 3 mantissa; exp=15,mant=7 -> NaN
        int s = (v >> 7) & 1;
        int e = (v >> 3) & 0x0F;
        int m = v & 0x07;
        float f43;
        if (e == 15 && m == 7) {
            f43 = NAN;
        } else if (e == 0) {
            f43 = ldexpf((float)m / 8.0f, -6);
        } else {
            f43 = ldexpf(1.0f + (float)m / 8.0f, e - 7);
        }
        V4_FP8_E4M3_LUT[v] = s ? -f43 : f43;

        // E5M2: 1 sign, 5 exp (bias 15), 2 mantissa; exp=31,mant=0 -> Inf, mant!=0 -> NaN
        int e5 = (v >> 2) & 0x1F;
        int m2 = v & 0x03;
        float f52;
        if (e5 == 31) {
            f52 = (m2 == 0) ? INFINITY : NAN;
        } else if (e5 == 0) {
            f52 = ldexpf((float)m2 / 4.0f, -14);
        } else {
            f52 = ldexpf(1.0f + (float)m2 / 4.0f, e5 - 15);
        }
        V4_FP8_E5M2_LUT[v] = s ? -f52 : f52;
    }
    V4_FP8_LUTS_READY = 1;
}

int tripi_v4_fp8_e4m3_dequant(const uint8_t *src, int n, float scale, float *dst) {
    if (!src || !dst || n < 0) return TRIPI_EINVAL;
    v4_init_fp8_luts();
    float32x4_t vs = vdupq_n_f32(scale);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float tmp[4] = {
            V4_FP8_E4M3_LUT[src[i + 0]],
            V4_FP8_E4M3_LUT[src[i + 1]],
            V4_FP8_E4M3_LUT[src[i + 2]],
            V4_FP8_E4M3_LUT[src[i + 3]],
        };
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(tmp), vs));
    }
    for (; i < n; i++) dst[i] = V4_FP8_E4M3_LUT[src[i]] * scale;
    return TRIPI_OK;
}

int tripi_v4_fp8_e5m2_dequant(const uint8_t *src, int n, float scale, float *dst) {
    if (!src || !dst || n < 0) return TRIPI_EINVAL;
    v4_init_fp8_luts();
    float32x4_t vs = vdupq_n_f32(scale);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float tmp[4] = {
            V4_FP8_E5M2_LUT[src[i + 0]],
            V4_FP8_E5M2_LUT[src[i + 1]],
            V4_FP8_E5M2_LUT[src[i + 2]],
            V4_FP8_E5M2_LUT[src[i + 3]],
        };
        vst1q_f32(dst + i, vmulq_f32(vld1q_f32(tmp), vs));
    }
    for (; i < n; i++) dst[i] = V4_FP8_E5M2_LUT[src[i]] * scale;
    return TRIPI_OK;
}

int tripi_v4_verify_tree_validate(const TriPiVerifyTree *tree) {
    if (!tree || tree->count == 0 || tree->count > TRIPI_V4_MAX_TREE) return TRIPI_EINVAL;
    if (tree->parent[0] != -1 || tree->depth[0] != 0) return TRIPI_EINVAL;
    if ((tree->ancestor_mask[0] & 1u) == 0 || tree->ancestor_mask[0] != 1u) return TRIPI_EINVAL;
    for (uint32_t i = 1; i < tree->count; i++) {
        int16_t par = tree->parent[i];
        if (par < 0 || (uint32_t)par >= i) return TRIPI_EINVAL;
        if (tree->depth[i] != (uint16_t)(tree->depth[par] + 1u)) return TRIPI_EINVAL;
        uint16_t expected_mask = (uint16_t)(tree->ancestor_mask[par] | (uint16_t)(1u << i));
        if (tree->ancestor_mask[i] != expected_mask) return TRIPI_EINVAL;
    }
    return TRIPI_OK;
}

#endif // TRIPI_SPEC_INC
