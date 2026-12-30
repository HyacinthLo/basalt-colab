// engram_transcode.c - Zero-dependency streaming Q6_K -> Q5_K / Q4_K Engram row transcoder.
//
// Reads exact Q6_K (210 B / 256-value super-block) Engram rows from stdin and pwrites
// transcoded Q5_K (176 B, ggml type_id 13) or Q4_K (144 B, ggml type_id 12) rows directly
// to an output file at a byte offset. Used by pfetch.py on Colab G4 so 150.21 GiB Q6_K
// Engram packs (e.g. florian862-art STQ-1.75) fit 100% in host RAM (125.89 GiB Q5_K or
// 103.00 GiB Q4_K, 0 bytes on slow SSD) from a single upstream .basalt URL.
//
// Build: gcc -O3 -march=native -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror basalt_colab/vm/engram_transcode.c -lm -o engram_transcode
// Usage: engram_transcode --mode <q6k_to_q5k|q6k_to_q4k> --rows <N> --out <PATH> --offset <BYTES>
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define Q6K_ROW_BYTES 210
#define Q5K_ROW_BYTES 176
#define Q4K_ROW_BYTES 144
#define ROW_VALUES 256
#define BATCH_ROWS 4096

enum transcode_mode {
    MODE_Q6K_TO_Q5K = 1,
    MODE_Q6K_TO_Q4K = 2,
};

static float g_fp16_lut[65536];

static void init_fp16_lut(void) {
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint32_t sign = (h >> 15) & 1u;
        uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t man = h & 0x3FFu;
        uint32_t f;
        if (exp == 0u) {
            if (man == 0u) {
                f = sign << 31;
            } else {
                exp = 127u - 15u + 1u;
                while (!(man & 0x400u)) {
                    man <<= 1;
                    --exp;
                }
                man &= 0x3FFu;
                f = (sign << 31) | (exp << 23) | (man << 13);
            }
        } else if (exp == 31u) {
            f = (sign << 31) | 0x7F800000u | (man << 13);
        } else {
            f = (sign << 31) | ((exp + 112u) << 23) | (man << 13);
        }
        memcpy(&g_fp16_lut[h], &f, sizeof(float));
    }
}

static inline uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)(v >> 8);
}

static inline uint16_t fp32_to_fp16(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t man = bits & 0x7FFFFFu;

    if (exp == 255u) {
        if (man == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7E00u | (uint16_t)(man >> 13));
    }
    const int32_t unbiased = (int32_t)exp - 127;
    if (unbiased > 15) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    if (unbiased >= -14) {
        uint32_t h_exp = (uint32_t)(unbiased + 15);
        uint32_t h_man = man >> 13;
        if ((man & 0x1000u) && ((man & 0xFFFu) != 0u || (h_man & 1u))) {
            ++h_man;
            if (h_man == 0x400u) {
                h_man = 0u;
                ++h_exp;
                if (h_exp >= 31u) return (uint16_t)(sign | 0x7BFFu);
            }
        }
        return (uint16_t)(sign | (h_exp << 10) | h_man);
    }
    if (unbiased >= -24) {
        const uint32_t rshift = (uint32_t)(-14 - unbiased) + 13u;
        const uint32_t full = 0x800000u | man;
        uint32_t h_man = full >> rshift;
        const uint32_t rem = full & ((1u << rshift) - 1u);
        const uint32_t half = 1u << (rshift - 1u);
        if (rem > half || (rem == half && (h_man & 1u))) {
            ++h_man;
        }
        return (uint16_t)(sign | h_man);
    }
    return sign;
}

// Mirrors Basalt include/basalt/artifact/dequant.hpp::dequantize_q6_K verbatim.
static inline void dequantize_q6_k(const uint8_t *restrict block, float *restrict out) {
    const uint8_t *ql = block;
    const uint8_t *qh = block + 128;
    const int8_t *sc = (const int8_t *)(block + 192);
    const float d = g_fp16_lut[read_u16_le(block + 208)];
    for (int half = 0; half < 2; ++half) {
        float *restrict y = out + half * 128;
        const uint8_t *restrict qlh = ql + half * 64;
        const uint8_t *restrict qhh = qh + half * 32;
        const int8_t *restrict sch = sc + half * 8;
        for (int s = 0; s < 2; ++s) {
            const float d0 = d * (float)sch[s + 0];
            const float d2 = d * (float)sch[s + 2];
            const float d4 = d * (float)sch[s + 4];
            const float d6 = d * (float)sch[s + 6];
            const int base = s * 16;
            for (int i = 0; i < 16; ++i) {
                const int l = base + i;
                const uint8_t a = qlh[l];
                const uint8_t b = qlh[l + 32];
                const uint8_t h = qhh[l];
                y[l + 0]  = d0 * (float)((int)((a & 0x0Fu) | ((h & 3u) << 4)) - 32);
                y[l + 32] = d2 * (float)((int)((b & 0x0Fu) | (((h >> 2) & 3u) << 4)) - 32);
                y[l + 64] = d4 * (float)((int)((a >> 4)    | (((h >> 4) & 3u) << 4)) - 32);
                y[l + 96] = d6 * (float)((int)((b >> 4)    | (((h >> 6) & 3u) << 4)) - 32);
            }
        }
    }
}

// Inverse of Basalt include/basalt/artifact/dequant.hpp::get_scale_min_k4.
static inline void pack_scales_k4(const uint8_t sc[8], const uint8_t mn[8], uint8_t *restrict out) {
    for (int j = 0; j < 4; ++j) {
        out[j] = (uint8_t)(sc[j] & 63u);
        out[j + 4] = (uint8_t)(mn[j] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        out[j + 4] = (uint8_t)((sc[j] & 0x0Fu) | ((mn[j] & 0x0Fu) << 4));
        out[j - 4] |= (uint8_t)(((sc[j] >> 4) & 0x03u) << 6);
        out[j]     |= (uint8_t)(((mn[j] >> 4) & 0x03u) << 6);
    }
}

static inline void quantize_k_row(const float *restrict x, uint8_t *restrict dst, int is_q5k) {
    const int nmax = is_q5k ? 31 : 15;
    const float inv_nmax = is_q5k ? (1.0f / 31.0f) : (1.0f / 15.0f);
    float scales_f[8];
    float mins_f[8];
    float max_scale = 0.0f;
    float max_min = 0.0f;

    for (int b = 0; b < 8; ++b) {
        const float *restrict xb = x + b * 32;
        float min_v = xb[0];
        float max_v = xb[0];
        for (int i = 1; i < 32; ++i) {
            const float v = xb[i];
            if (v < min_v) min_v = v;
            if (v > max_v) max_v = v;
        }
        if (min_v > 0.0f) min_v = 0.0f;
        const float sf = (max_v > min_v) ? ((max_v - min_v) * inv_nmax) : 0.0f;
        const float mf = -min_v;
        scales_f[b] = sf;
        mins_f[b] = mf;
        if (sf > max_scale) max_scale = sf;
        if (mf > max_min) max_min = mf;
    }

    const uint16_t d_h = (max_scale > 0.0f) ? fp32_to_fp16(max_scale * (1.0f / 63.0f)) : 0u;
    const uint16_t dmin_h = (max_min > 0.0f) ? fp32_to_fp16(max_min * (1.0f / 63.0f)) : 0u;
    const float d_eff = g_fp16_lut[d_h];
    const float dmin_eff = g_fp16_lut[dmin_h];
    const float inv_d = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
    const float inv_dmin = (dmin_eff > 0.0f) ? (1.0f / dmin_eff) : 0.0f;

    uint8_t sc[8];
    uint8_t mn[8];
    for (int b = 0; b < 8; ++b) {
        int s = (int)(scales_f[b] * inv_d + 0.5f);
        if (s < 0) s = 0;
        else if (s > 63) s = 63;
        int m = (int)(mins_f[b] * inv_dmin + 0.5f);
        if (m < 0) m = 0;
        else if (m > 63) m = 63;
        sc[b] = (uint8_t)s;
        mn[b] = (uint8_t)m;
    }

    write_u16_le(dst, d_h);
    write_u16_le(dst + 2, dmin_h);
    pack_scales_k4(sc, mn, dst + 4);

    if (is_q5k) {
        uint8_t *restrict qh = dst + 16;
        uint8_t *restrict ql = dst + 48;
        memset(qh, 0, 32);
        for (int g = 0; g < 4; ++g) {
            const float d1 = d_eff * (float)sc[g * 2];
            const float m1 = dmin_eff * (float)mn[g * 2];
            const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            const float d2 = d_eff * (float)sc[g * 2 + 1];
            const float m2 = dmin_eff * (float)mn[g * 2 + 1];
            const float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
            const float *restrict x0 = x + g * 64;
            const float *restrict x1 = x0 + 32;
            uint8_t *restrict ql_g = ql + g * 32;
            const uint8_t u1 = (uint8_t)(1u << (2 * g));
            const uint8_t u2 = (uint8_t)(2u << (2 * g));
            for (int l = 0; l < 32; ++l) {
                int q0 = (int)((x0[l] + m1) * id1 + 0.5f);
                if (q0 < 0) q0 = 0;
                else if (q0 > 31) q0 = 31;
                int q1 = (int)((x1[l] + m2) * id2 + 0.5f);
                if (q1 < 0) q1 = 0;
                else if (q1 > 31) q1 = 31;
                ql_g[l] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                qh[l] |= (uint8_t)(((q0 >> 4) ? u1 : 0u) | ((q1 >> 4) ? u2 : 0u));
            }
        }
    } else {
        uint8_t *restrict ql = dst + 16;
        for (int g = 0; g < 4; ++g) {
            const float d1 = d_eff * (float)sc[g * 2];
            const float m1 = dmin_eff * (float)mn[g * 2];
            const float id1 = (d1 > 0.0f) ? (1.0f / d1) : 0.0f;
            const float d2 = d_eff * (float)sc[g * 2 + 1];
            const float m2 = dmin_eff * (float)mn[g * 2 + 1];
            const float id2 = (d2 > 0.0f) ? (1.0f / d2) : 0.0f;
            const float *restrict x0 = x + g * 64;
            const float *restrict x1 = x0 + 32;
            uint8_t *restrict ql_g = ql + g * 32;
            for (int l = 0; l < 32; ++l) {
                int q0 = (int)((x0[l] + m1) * id1 + 0.5f);
                if (q0 < 0) q0 = 0;
                else if (q0 > nmax) q0 = nmax;
                int q1 = (int)((x1[l] + m2) * id2 + 0.5f);
                if (q1 < 0) q1 = 0;
                else if (q1 > nmax) q1 = nmax;
                ql_g[l] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
            }
        }
    }
}

static int read_exact(int fd, uint8_t *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        const ssize_t r = read(fd, buf + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return 0;
        got += (size_t)r;
    }
    return 1;
}

static int pwrite_exact(int fd, const uint8_t *buf, size_t n, off_t off) {
    size_t put = 0;
    while (put < n) {
        const ssize_t w = pwrite(fd, buf + put, n - put, off + (off_t)put);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        put += (size_t)w;
    }
    return 0;
}

static int parse_u64(const char *s, uint64_t *out) {
    if (!s || !*s || s[0] == '-') return -1;
    errno = 0;
    char *end = NULL;
    const unsigned long long v = strtoull(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

int main(int argc, char **argv) {
    enum transcode_mode mode = (enum transcode_mode)0;
    uint64_t total_rows = 0;
    uint64_t out_offset = 0;
    const char *out_path = NULL;
    int have_rows = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "q6k_to_q5k") == 0) mode = MODE_Q6K_TO_Q5K;
            else if (strcmp(m, "q6k_to_q4k") == 0) mode = MODE_Q6K_TO_Q4K;
            else {
                fprintf(stderr, "engram_transcode: unsupported mode: %s\n", m);
                return 2;
            }
        } else if (strcmp(argv[i], "--rows") == 0 && i + 1 < argc) {
            if (parse_u64(argv[++i], &total_rows) != 0 || total_rows == 0) {
                fprintf(stderr, "engram_transcode: invalid --rows\n");
                return 2;
            }
            have_rows = 1;
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--offset") == 0 && i + 1 < argc) {
            if (parse_u64(argv[++i], &out_offset) != 0) {
                fprintf(stderr, "engram_transcode: invalid --offset\n");
                return 2;
            }
        } else {
            fprintf(stderr, "usage: engram_transcode --mode <q6k_to_q5k|q6k_to_q4k> --rows <N> --out <PATH> --offset <BYTES>\n");
            return 2;
        }
    }

    if (!mode || !have_rows || !out_path) {
        fprintf(stderr, "usage: engram_transcode --mode <q6k_to_q5k|q6k_to_q4k> --rows <N> --out <PATH> --offset <BYTES>\n");
        return 2;
    }

    const int is_q5k = (mode == MODE_Q6K_TO_Q5K);
    const size_t dst_row_bytes = is_q5k ? Q5K_ROW_BYTES : Q4K_ROW_BYTES;
    if (total_rows > (uint64_t)INT64_MAX / dst_row_bytes ||
        out_offset > (uint64_t)INT64_MAX - total_rows * dst_row_bytes) {
        fprintf(stderr, "engram_transcode: output offset overflow\n");
        return 2;
    }

    init_fp16_lut();

    const int out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) {
        fprintf(stderr, "engram_transcode: open(%s): %s\n", out_path, strerror(errno));
        return 1;
    }

    uint8_t *in_buf = (uint8_t *)malloc((size_t)BATCH_ROWS * Q6K_ROW_BYTES);
    uint8_t *out_buf = (uint8_t *)malloc((size_t)BATCH_ROWS * dst_row_bytes);
    if (!in_buf || !out_buf) {
        fprintf(stderr, "engram_transcode: malloc failed\n");
        free(in_buf);
        free(out_buf);
        close(out_fd);
        return 1;
    }

    uint64_t done = 0;
    off_t cur_off = (off_t)out_offset;
    float tmp[ROW_VALUES];
    int rc = 0;

    while (done < total_rows) {
        const size_t batch = (total_rows - done > BATCH_ROWS) ? BATCH_ROWS : (size_t)(total_rows - done);
        const int rr = read_exact(STDIN_FILENO, in_buf, batch * Q6K_ROW_BYTES);
        if (rr <= 0) {
            fprintf(stderr, "engram_transcode: %s after %llu/%llu rows\n",
                    rr == 0 ? "unexpected EOF" : strerror(errno),
                    (unsigned long long)done, (unsigned long long)total_rows);
            rc = 1;
            break;
        }
        for (size_t r = 0; r < batch; ++r) {
            dequantize_q6_k(in_buf + r * Q6K_ROW_BYTES, tmp);
            quantize_k_row(tmp, out_buf + r * dst_row_bytes, is_q5k);
        }
        if (pwrite_exact(out_fd, out_buf, batch * dst_row_bytes, cur_off) != 0) {
            fprintf(stderr, "engram_transcode: pwrite(%s): %s\n", out_path, strerror(errno));
            rc = 1;
            break;
        }
        cur_off += (off_t)(batch * dst_row_bytes);
        done += batch;
    }

    if (rc == 0) {
        uint8_t extra = 0;
        const ssize_t trail = read(STDIN_FILENO, &extra, 1);
        if (trail > 0) {
            fprintf(stderr, "engram_transcode: unexpected trailing input bytes beyond %llu rows\n",
                    (unsigned long long)total_rows);
            rc = 1;
        }
    }

    free(in_buf);
    free(out_buf);
    if (close(out_fd) != 0 && rc == 0) {
        fprintf(stderr, "engram_transcode: close(%s): %s\n", out_path, strerror(errno));
        rc = 1;
    }
    return rc;
}
