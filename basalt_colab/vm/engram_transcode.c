// engram_transcode.c - Zero-dependency streaming Q6_K -> Q5_K / Q4_K Engram row transcoder CLI.
//
// Reads exact Q6_K (210 B / 256-value super-block) Engram rows from stdin and pwrites
// transcoded Q5_K (176 B, ggml type_id 13) or Q4_K (144 B, ggml type_id 12) rows directly
// to an output file at a byte offset.
//
// Build: gcc -O3 -march=native -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror basalt_colab/vm/engram_transcode.c -lm -o engram_transcode
// Usage: engram_transcode --mode <q6k_to_q5k|q6k_to_q4k> --rows <N> --out <PATH> --offset <BYTES>
#define _POSIX_C_SOURCE 200809L

#include "engram_transcode_core.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define BATCH_ROWS 4096

enum transcode_mode {
    MODE_Q6K_TO_Q5K = 1,
    MODE_Q6K_TO_Q4K = 2,
};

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
