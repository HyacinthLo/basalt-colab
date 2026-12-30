// Standalone in-place rank-1/rank-2 directional ablation (W' = W - s * Q * (Q^T * W)) on Basalt tensors.
// Uses original block scales + unbiased stochastic rounding for Q6_K, Q5_K, and Q8_0 so small low-rank edits
// are not erased by round-to-nearest quantization while preserving imatrix-calibrated block scales.
// Supports native BF16 (round-to-nearest-even) and Basalt block_mxfp8 (dynamic UE8M0 sub-block scale +
// unbiased stochastic rounding on the OCP FP8 E4M3 grid) for DeepSeek-V4.1-Flash and Mistral 5 Flash.
// Usage: abliterate Q_BIN PLAN_TXT
#define _FILE_OFFSET_BITS 64

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

enum ggml_type {
    GGML_TYPE_F32   = 0,
    GGML_TYPE_Q8_0  = 8,
    GGML_TYPE_Q5_K  = 13,
    GGML_TYPE_Q6_K  = 14,
    GGML_TYPE_BF16  = 30,
    GGML_TYPE_MXFP8 = 46,
};

static inline float ggml_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline int is_supported_type(enum ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q6_K || type == GGML_TYPE_BF16 || type == GGML_TYPE_MXFP8;
}

static inline size_t ggml_row_size(enum ggml_type type, int64_t ne0) {
    if (ne0 <= 0) return 0;
    switch (type) {
        case GGML_TYPE_F32:   return (size_t) ne0 * sizeof(float);
        case GGML_TYPE_Q8_0:  return (ne0 % 32 == 0)  ? (size_t) (ne0 / 32)  * 34  : 0;
        case GGML_TYPE_Q5_K:  return (ne0 % 256 == 0) ? (size_t) (ne0 / 256) * 176 : 0;
        case GGML_TYPE_Q6_K:  return (ne0 % 256 == 0) ? (size_t) (ne0 / 256) * 210 : 0;
        case GGML_TYPE_BF16:  return (size_t) ne0 * sizeof(uint16_t);
        case GGML_TYPE_MXFP8: return (ne0 % 128 == 0) ? (size_t) (ne0 / 128) * 132 : 0;
        default: return 0;
    }
}

static inline const char * ggml_type_name(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:   return "f32";
        case GGML_TYPE_Q8_0:  return "q8_0";
        case GGML_TYPE_Q5_K:  return "q5_K";
        case GGML_TYPE_Q6_K:  return "q6_K";
        case GGML_TYPE_BF16:  return "bf16";
        case GGML_TYPE_MXFP8: return "mxfp8";
        default: return "unknown";
    }
}

static inline float bf16_to_fp32(uint16_t h) {
    uint32_t bits = ((uint32_t) h) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t fp32_to_bf16_rne(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t) ((bits >> 16) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return (uint16_t) ((bits + rounding_bias) >> 16);
}

// Matches Basalt's block_mxfp8 (include/basalt/ggml/ggml_common.h):
// 128 values in four 32-value sub-blocks: uint8_t d[4] (UE8M0) followed by uint8_t qs[128] (OCP E4M3).
static inline float ue8m0_to_fp32(uint8_t u) {
    if (u == 0xFFu) return 0.0f;
    const uint32_t bits = (u == 0u) ? 0x00400000u : ((uint32_t) u << 23);
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline float e4m3_to_fp32(uint8_t b) {
    const uint32_t sign = (uint32_t) (b >> 7);
    const int e = (b >> 3) & 0xF;
    const int m = b & 0x7;
    if (e == 15 && m == 7) return 0.0f;
    const float v = (e == 0) ? ldexpf((float) m, -9) : ldexpf(1.0f + (float) m * 0.125f, e - 7);
    return sign ? -v : v;
}

static float g_e4m3_pos[127];

static void init_e4m3_table(void) {
    for (int c = 0; c < 127; c++) {
        g_e4m3_pos[c] = e4m3_to_fp32((uint8_t) c);
    }
}

static inline uint64_t splitmix64(uint64_t * state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Uniform double in [0, 1) with exact 0 exclusion of 1.0 so exact integers stay unchanged under floor(x + u).
static inline double rand_u01(uint64_t * state) {
    return (double) (splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static inline int stoch_round_clamp(double x, int lo, int hi, uint64_t * rng) {
    double fl = floor(x);
    double frac = x - fl;
    int q = (int) fl + (frac > 0.0 && rand_u01(rng) < frac ? 1 : 0);
    if (q < lo) q = lo;
    if (q > hi) q = hi;
    return q;
}

static inline uint16_t read_u16(const uint8_t * p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static void dequant_row_q8_0(const uint8_t * src, float * dst, int64_t ne0) {
    const int64_t nb = ne0 / 32;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t * blk = src + (size_t) i * 34;
        const float d = ggml_fp16_to_fp32(read_u16(blk));
        const int8_t * qs = (const int8_t *) (blk + 2);
        float * y = dst + (size_t) i * 32;
        for (int j = 0; j < 32; j++) y[j] = (float) qs[j] * d;
    }
}

static void dequant_row_q5_K(const uint8_t * src, float * dst, int64_t ne0) {
    const int64_t nb = ne0 / 256;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t * blk = src + (size_t) i * 176;
        const float d    = ggml_fp16_to_fp32(read_u16(blk + 0));
        const float dmin = ggml_fp16_to_fp32(read_u16(blk + 2));
        const uint8_t * scales = blk + 4;
        const uint8_t * qh     = blk + 16;
        const uint8_t * ql     = blk + 48;
        float * y = dst + (size_t) i * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = dmin * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = dmin * m;
            for (int l = 0; l < 32; l++) y[l +  0] = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) y[l + 32] = d2 * ((ql[l] >>  4) + (qh[l] & u2 ? 16 : 0)) - m2;
            y += 64; ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
        }
    }
}

static void dequant_row_q6_K(const uint8_t * src, float * dst, int64_t ne0) {
    const int64_t nb = ne0 / 256;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t * blk = src + (size_t) i * 210;
        const uint8_t * ql  = blk + 0;
        const uint8_t * qh  = blk + 128;
        const int8_t  * sc  = (const int8_t *) (blk + 192);
        const float d       = ggml_fp16_to_fp32(read_u16(blk + 208));
        float * y = dst + (size_t) i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int8_t q1 = (int8_t) ((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t) ((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t) ((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

static void dequant_row_bf16(const uint8_t * src, float * dst, int64_t ne0) {
    for (int64_t j = 0; j < ne0; j++) {
        dst[j] = bf16_to_fp32(read_u16(src + (size_t) j * 2));
    }
}

static void dequant_row_mxfp8(const uint8_t * src, float * dst, int64_t ne0) {
    const int64_t nb = ne0 / 128;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t * blk = src + (size_t) i * 132;
        const uint8_t * d_arr = blk;
        const uint8_t * qs_all = blk + 4;
        for (int s = 0; s < 4; s++) {
            const float d = ue8m0_to_fp32(d_arr[s]);
            const uint8_t * qs = qs_all + (size_t) s * 32;
            float * y = dst + (size_t) i * 128 + (size_t) s * 32;
            for (int j = 0; j < 32; j++) y[j] = e4m3_to_fp32(qs[j]) * d;
        }
    }
}

static void requant_row_bf16_rne(const float * src, uint8_t * dst, int64_t ne0) {
    for (int64_t j = 0; j < ne0; j++) {
        uint16_t h = fp32_to_bf16_rne(src[j]);
        memcpy(dst + (size_t) j * 2, &h, sizeof(h));
    }
}

// Requantize one row of Basalt block_mxfp8 (132 bytes per 128 elements: 4 UE8M0 scales + 128 E4M3 codes).
// Recomputes exact UE8M0 sub-block scale from post-edit amax (preventing overflow/clipping) and applies
// unbiased stochastic rounding on the non-uniform OCP E4M3 grid so small low-rank projections are preserved.
static void requant_row_mxfp8_stoch(const float * src, uint8_t * dst, int64_t ne0, uint64_t * rng) {
    const int64_t nb = ne0 / 128;
    for (int64_t i = 0; i < nb; i++) {
        uint8_t * blk = dst + (size_t) i * 132;
        uint8_t * d_arr = blk;
        uint8_t * qs_all = blk + 4;
        for (int s = 0; s < 4; s++) {
            const float * x = src + (size_t) i * 128 + (size_t) s * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float ax = fabsf(x[j]);
                if (ax > amax) amax = ax;
            }
            int exp_i = 0;
            if (amax > 0.0f) {
                const float ratio = amax / 448.0f;
                int e = (int) ceilf(log2f(ratio));
                if (e < -127) e = -127;
                if (e > 127) e = 127;
                exp_i = e + 127;
            }
            d_arr[s] = (uint8_t) exp_i;
            const double d = (double) ue8m0_to_fp32((uint8_t) exp_i);
            const double inv_d = d > 0.0 ? 1.0 / d : 0.0;
            uint8_t * qs = qs_all + (size_t) s * 32;
            for (int j = 0; j < 32; j++) {
                const float xf = x[j];
                const double av = fabs((double) xf) * inv_d;
                int code = 0;
                if (av <= 0.0) {
                    code = 0;
                } else if (av >= 448.0) {
                    code = 126;
                } else {
                    int lo = 0, hi = 126;
                    while (lo + 1 < hi) {
                        int mid = (lo + hi) >> 1;
                        if ((double) g_e4m3_pos[mid] <= av) lo = mid;
                        else hi = mid;
                    }
                    const double v_lo = (double) g_e4m3_pos[lo];
                    const double v_hi = (double) g_e4m3_pos[hi];
                    const double span = v_hi - v_lo;
                    const double frac = span > 0.0 ? (av - v_lo) / span : 0.0;
                    code = (frac > 0.0 && rand_u01(rng) < frac) ? hi : lo;
                }
                qs[j] = (uint8_t) ((uint8_t) code | ((code != 0 && xf < 0.0f) ? 0x80u : 0x00u));
            }
        }
    }
}

// Fixed-scale stochastic requantization for one row of Q8_0 (34 bytes per 32 elements: fp16 d, int8 qs[32]).
static void requant_row_q8_0_stoch(const float * src, uint8_t * dst, int64_t ne0, uint64_t * rng) {
    const int64_t nb = ne0 / 32;
    for (int64_t i = 0; i < nb; i++) {
        uint8_t * blk = dst + (size_t) i * 34;
        const double d = (double) ggml_fp16_to_fp32(read_u16(blk));
        if (d == 0.0) continue;
        const double inv_d = 1.0 / d;
        int8_t * qs = (int8_t *) (blk + 2);
        const float * x = src + (size_t) i * 32;
        for (int j = 0; j < 32; j++) {
            qs[j] = (int8_t) stoch_round_clamp((double) x[j] * inv_d, -127, 127, rng);
        }
    }
}

// Fixed-scale stochastic requantization for one row of Q5_K (176 bytes per 256 elements:
// fp16 d [0..1], fp16 dmin [2..3], uint8 scales[12] [4..15], uint8 qh[32] [16..47], uint8 qs[128] [48..175]).
static void requant_row_q5_K_stoch(const float * src, uint8_t * dst, int64_t ne0, uint64_t * rng) {
    const int64_t nb = ne0 / 256;
    for (int64_t i = 0; i < nb; i++) {
        uint8_t * blk = dst + (size_t) i * 176;
        const double d    = (double) ggml_fp16_to_fp32(read_u16(blk + 0));
        const double dmin = (double) ggml_fp16_to_fp32(read_u16(blk + 2));
        const uint8_t * scales = blk + 4;
        uint8_t * qh = blk + 16;
        uint8_t * ql = blk + 48;
        memset(qh, 0, 32);

        const float * x = src + (size_t) i * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1_q, sc2, m2_q;
            get_scale_min_k4(is + 0, scales, &sc1, &m1_q);
            get_scale_min_k4(is + 1, scales, &sc2, &m2_q);
            const double d1 = d * (double) sc1, m1 = dmin * (double) m1_q;
            const double d2 = d * (double) sc2, m2 = dmin * (double) m2_q;
            const double inv_d1 = d1 != 0.0 ? 1.0 / d1 : 0.0;
            const double inv_d2 = d2 != 0.0 ? 1.0 / d2 : 0.0;
            for (int l = 0; l < 32; l++) {
                int q1 = d1 != 0.0 ? stoch_round_clamp(((double) x[l +  0] + m1) * inv_d1, 0, 31, rng) : 0;
                int q2 = d2 != 0.0 ? stoch_round_clamp(((double) x[l + 32] + m2) * inv_d2, 0, 31, rng) : 0;
                ql[l] = (uint8_t) ((q1 & 0xF) | ((q2 & 0xF) << 4));
                if (q1 & 16) qh[l] |= u1;
                if (q2 & 16) qh[l] |= u2;
            }
            x += 64;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// Fixed-scale stochastic requantization for one row of Q6_K (210 bytes per 256 elements:
// uint8 ql[128] [0..127], uint8 qh[64] [128..191], int8 scales[16] [192..207], fp16 d [208..209]).
static void requant_row_q6_K_stoch(const float * src, uint8_t * dst, int64_t ne0, uint64_t * rng) {
    const int64_t nb = ne0 / 256;
    for (int64_t i = 0; i < nb; i++) {
        uint8_t * blk = dst + (size_t) i * 210;
        uint8_t * ql = blk + 0;
        uint8_t * qh = blk + 128;
        const int8_t * sc = (const int8_t *) (blk + 192);
        const double d = (double) ggml_fp16_to_fp32(read_u16(blk + 208));

        const float * x = src + (size_t) i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const double s0 = d * (double) sc[is + 0];
                const double s2 = d * (double) sc[is + 2];
                const double s4 = d * (double) sc[is + 4];
                const double s6 = d * (double) sc[is + 6];
                const int q1 = (s0 != 0.0 ? stoch_round_clamp((double) x[l +  0] / s0, -32, 31, rng) : 0) + 32;
                const int q2 = (s2 != 0.0 ? stoch_round_clamp((double) x[l + 32] / s2, -32, 31, rng) : 0) + 32;
                const int q3 = (s4 != 0.0 ? stoch_round_clamp((double) x[l + 64] / s4, -32, 31, rng) : 0) + 32;
                const int q4 = (s6 != 0.0 ? stoch_round_clamp((double) x[l + 96] / s6, -32, 31, rng) : 0) + 32;
                ql[l +  0] = (uint8_t) ((q1 & 0xF) | ((q3 & 0xF) << 4));
                ql[l + 32] = (uint8_t) ((q2 & 0xF) | ((q4 & 0xF) << 4));
                qh[l] = (uint8_t) (((q1 >> 4) & 3) | (((q2 >> 4) & 3) << 2) |
                                   (((q3 >> 4) & 3) << 4) | (((q4 >> 4) & 3) << 6));
            }
            x  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static int dequant_matrix(enum ggml_type type, const uint8_t * raw, float * W, int64_t ne0, int64_t ne1, size_t row_bytes) {
    if (type == GGML_TYPE_F32) {
        memcpy(W, raw, (size_t) ne1 * row_bytes);
        return 0;
    }
    if (!is_supported_type(type)) {
        fprintf(stderr, "abliterate: unsupported type %d\n", (int) type);
        return -1;
    }
    #pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < ne1; r++) {
        const uint8_t * src = raw + (size_t) r * row_bytes;
        float * dst = W + (size_t) r * (size_t) ne0;
        if (type == GGML_TYPE_Q8_0) dequant_row_q8_0(src, dst, ne0);
        else if (type == GGML_TYPE_Q5_K) dequant_row_q5_K(src, dst, ne0);
        else if (type == GGML_TYPE_Q6_K) dequant_row_q6_K(src, dst, ne0);
        else if (type == GGML_TYPE_BF16) dequant_row_bf16(src, dst, ne0);
        else if (type == GGML_TYPE_MXFP8) dequant_row_mxfp8(src, dst, ne0);
    }
    return 0;
}

static int project_qt_w(
    const double * q0, const double * q1, int has_q1,
    const float * W, int64_t ne0, int64_t ne1,
    double * P0, double * P1, double * out_norm
) {
    memset(P0, 0, (size_t) ne0 * sizeof(double));
    memset(P1, 0, (size_t) ne0 * sizeof(double));
    int omp_oom = 0;
    #pragma omp parallel
    {
        double * l0 = (double *) calloc((size_t) ne0, sizeof(double));
        double * l1 = has_q1 ? (double *) calloc((size_t) ne0, sizeof(double)) : NULL;
        int ok = (l0 != NULL && (!has_q1 || l1 != NULL));
        if (!ok) {
            #pragma omp atomic write
            omp_oom = 1;
        }
        #pragma omp for schedule(static)
        for (int64_t r = 0; r < ne1; r++) {
            if (!ok) continue;
            const double a0 = q0[r];
            const float * row = W + (size_t) r * (size_t) ne0;
            if (has_q1) {
                const double a1 = q1[r];
                for (int64_t c = 0; c < ne0; c++) {
                    const double w = (double) row[c];
                    l0[c] += a0 * w;
                    l1[c] += a1 * w;
                }
            } else {
                for (int64_t c = 0; c < ne0; c++) {
                    l0[c] += a0 * (double) row[c];
                }
            }
        }
        if (ok) {
            #pragma omp critical
            {
                if (has_q1) {
                    for (int64_t c = 0; c < ne0; c++) {
                        P0[c] += l0[c];
                        P1[c] += l1[c];
                    }
                } else {
                    for (int64_t c = 0; c < ne0; c++) {
                        P0[c] += l0[c];
                    }
                }
            }
        }
        free(l0);
        free(l1);
    }
    if (omp_oom) {
        fprintf(stderr, "abliterate: out of memory in OpenMP projection\n");
        return -1;
    }
    double norm2 = 0.0;
    if (has_q1) {
        for (int64_t c = 0; c < ne0; c++) {
            norm2 += P0[c] * P0[c] + P1[c] * P1[c];
        }
    } else {
        for (int64_t c = 0; c < ne0; c++) {
            norm2 += P0[c] * P0[c];
        }
    }
    *out_norm = sqrt(norm2);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s Q_BIN PLAN_TXT\n", argv[0]);
        return 2;
    }

    init_e4m3_table();

    FILE * fq = fopen(argv[1], "rb");
    if (!fq) {
        perror(argv[1]);
        return 1;
    }
    int64_t dim = 0;
    if (fread(&dim, sizeof(dim), 1, fq) != 1 || dim <= 0 || dim > 1048576) {
        fprintf(stderr, "abliterate: invalid Q_BIN header\n");
        fclose(fq);
        return 1;
    }
    double * q0 = (double *) malloc((size_t) dim * sizeof(double));
    double * q1 = (double *) malloc((size_t) dim * sizeof(double));
    if (!q0 || !q1 || fread(q0, sizeof(double), (size_t) dim, fq) != (size_t) dim ||
        fread(q1, sizeof(double), (size_t) dim, fq) != (size_t) dim) {
        fprintf(stderr, "abliterate: failed to read Q vectors\n");
        free(q0);
        free(q1);
        fclose(fq);
        return 1;
    }
    fclose(fq);

    int has_q1 = 0;
    for (int64_t i = 0; i < dim; i++) {
        if (q1[i] != 0.0) {
            has_q1 = 1;
            break;
        }
    }

    FILE * fp = fopen(argv[2], "r");
    if (!fp) {
        perror(argv[2]);
        free(q0);
        free(q1);
        return 1;
    }

    char line[4096];
    int count = 0;
    size_t total_bytes = 0;
    double max_err = 0.0;
    int rc = 0;

    // Reuse FILE* across consecutive tensors residing in the same target file (avoids 64-80 open/close cycles).
    FILE * fs = NULL;
    char open_path[2048] = {0};

    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '\0' || line[0] == '\n' || line[0] == '#') {
            continue;
        }
        char path[2048], name[256];
        int gtype = 0;
        long long ne0 = 0, ne1 = 0, off = 0, nbytes = 0;
        double scale = 0.0;
        if (sscanf(line, "%2047[^\t]\t%255[^\t]\t%d\t%lld\t%lld\t%lld\t%lld\t%lf",
                   path, name, &gtype, &ne0, &ne1, &off, &nbytes, &scale) != 8) {
            fprintf(stderr, "abliterate: malformed plan line: %s", line);
            rc = 1;
            break;
        }
        if (ne0 <= 0 || ne0 > 1048576 || ne1 != dim || off < 0 || nbytes <= 0 || !isfinite(scale)) {
            fprintf(stderr, "abliterate: invalid tensor bounds for %s (ne0=%lld ne1=%lld dim=%lld off=%lld nbytes=%lld scale=%g)\n",
                    name, ne0, ne1, (long long) dim, off, nbytes, scale);
            rc = 1;
            break;
        }
        enum ggml_type type = (enum ggml_type) gtype;
        if (!is_supported_type(type)) {
            fprintf(stderr, "abliterate: %s uses unsupported type %d\n", name, gtype);
            rc = 1;
            break;
        }
        size_t row_bytes = ggml_row_size(type, ne0);
        if (row_bytes == 0 || (size_t) ne1 * row_bytes != (size_t) nbytes) {
            fprintf(stderr, "abliterate: %s size mismatch: ne1*row_bytes=%zu != nbytes=%lld\n",
                    name, (size_t) ne1 * row_bytes, nbytes);
            rc = 1;
            break;
        }

        if (!fs || strcmp(open_path, path) != 0) {
            if (fs) {
                if (fflush(fs) != 0) {
                    fprintf(stderr, "abliterate: flush failed for %s\n", open_path);
                    fclose(fs);
                    fs = NULL;
                    rc = 1;
                    break;
                }
                fclose(fs);
                fs = NULL;
            }
            fs = fopen(path, "r+b");
            if (!fs) {
                perror(path);
                rc = 1;
                break;
            }
            snprintf(open_path, sizeof(open_path), "%s", path);
        }

        uint8_t * raw_in  = (uint8_t *) malloc((size_t) nbytes);
        uint8_t * raw_out = (uint8_t *) malloc((size_t) nbytes);
        float   * W       = (float   *) malloc((size_t) ne0 * (size_t) ne1 * sizeof(float));
        double  * P0      = (double  *) malloc((size_t) ne0 * sizeof(double));
        double  * P1      = (double  *) malloc((size_t) ne0 * sizeof(double));
        if (!raw_in || !raw_out || !W || !P0 || !P1) {
            fprintf(stderr, "abliterate: out of memory for %s\n", name);
            free(raw_in); free(raw_out); free(W); free(P0); free(P1);
            rc = 1;
            break;
        }

        if (fseeko(fs, (off_t) off, SEEK_SET) != 0 || fread(raw_in, 1, (size_t) nbytes, fs) != (size_t) nbytes) {
            fprintf(stderr, "abliterate: read failed for %s at %lld\n", name, off);
            free(raw_in); free(raw_out); free(W); free(P0); free(P1);
            rc = 1;
            break;
        }

        double norm_before = 0.0;
        if (dequant_matrix(type, raw_in, W, ne0, ne1, row_bytes) != 0 ||
            project_qt_w(q0, q1, has_q1, W, ne0, ne1, P0, P1, &norm_before) != 0) {
            free(raw_in); free(raw_out); free(W); free(P0); free(P1);
            rc = 1;
            break;
        }

        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < ne1; r++) {
            const double a0 = scale * q0[r];
            float * row = W + (size_t) r * (size_t) ne0;
            if (has_q1) {
                const double a1 = scale * q1[r];
                for (int64_t c = 0; c < ne0; c++) {
                    row[c] = (float) ((double) row[c] - a0 * P0[c] - a1 * P1[c]);
                }
            } else {
                for (int64_t c = 0; c < ne0; c++) {
                    row[c] = (float) ((double) row[c] - a0 * P0[c]);
                }
            }
        }

        const uint64_t tensor_seed = 0x243f6a8885a308d3ULL ^ ((uint64_t) (count + 1) * 0x9e3779b97f4a7c15ULL);
        if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) {
            memcpy(raw_out, raw_in, (size_t) nbytes);
            #pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < ne1; r++) {
                uint64_t rng = tensor_seed ^ ((uint64_t) r * 0xbf58476d1ce4e5b9ULL);
                const float * row_w = W + (size_t) r * (size_t) ne0;
                uint8_t * row_out = raw_out + (size_t) r * row_bytes;
                if (type == GGML_TYPE_Q8_0) {
                    requant_row_q8_0_stoch(row_w, row_out, ne0, &rng);
                } else if (type == GGML_TYPE_Q5_K) {
                    requant_row_q5_K_stoch(row_w, row_out, ne0, &rng);
                } else {
                    requant_row_q6_K_stoch(row_w, row_out, ne0, &rng);
                }
            }
        } else if (type == GGML_TYPE_BF16) {
            #pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < ne1; r++) {
                const float * row_w = W + (size_t) r * (size_t) ne0;
                uint8_t * row_out = raw_out + (size_t) r * row_bytes;
                requant_row_bf16_rne(row_w, row_out, ne0);
            }
        } else if (type == GGML_TYPE_MXFP8) {
            #pragma omp parallel for schedule(static)
            for (int64_t r = 0; r < ne1; r++) {
                uint64_t rng = tensor_seed ^ ((uint64_t) r * 0xbf58476d1ce4e5b9ULL);
                const float * row_w = W + (size_t) r * (size_t) ne0;
                uint8_t * row_out = raw_out + (size_t) r * row_bytes;
                requant_row_mxfp8_stoch(row_w, row_out, ne0, &rng);
            }
        } else {
            memcpy(raw_out, W, (size_t) nbytes);
        }

        if (fseeko(fs, (off_t) off, SEEK_SET) != 0 || fwrite(raw_out, 1, (size_t) nbytes, fs) != (size_t) nbytes) {
            fprintf(stderr, "abliterate: write failed for %s at %lld\n", name, off);
            free(raw_in); free(raw_out); free(W); free(P0); free(P1);
            rc = 1;
            break;
        }

        double norm_after = 0.0;
        if (dequant_matrix(type, raw_out, W, ne0, ne1, row_bytes) != 0 ||
            project_qt_w(q0, q1, has_q1, W, ne0, ne1, P0, P1, &norm_after) != 0) {
            free(raw_in); free(raw_out); free(W); free(P0); free(P1);
            rc = 1;
            break;
        }
        const double target = fabs(1.0 - scale);
        const double actual = norm_before > 0.0 ? norm_after / norm_before : 0.0;
        const double err = fabs(actual - target);
        if (err > max_err) {
            max_err = err;
        }
        printf("abliterated %-34s type=%-5s scale=%.4f target=%.4f actual=%.4f\n",
               name, ggml_type_name(type), scale, target, actual);
        fflush(stdout);

        free(raw_in);
        free(raw_out);
        free(W);
        free(P0);
        free(P1);
        count++;
        total_bytes += (size_t) nbytes;
    }

    if (fs) {
        if (rc == 0 && fflush(fs) != 0) {
            fprintf(stderr, "abliterate: final flush failed for %s\n", open_path);
            rc = 1;
        }
        fclose(fs);
    }
    fclose(fp);
    free(q0);
    free(q1);
    if (rc != 0) return rc;
    printf("abliterate done: %d tensors, %zu bytes, max_ratio_err=%.4f\n", count, total_bytes, max_err);
    return count > 0 ? 0 : 1;
}
