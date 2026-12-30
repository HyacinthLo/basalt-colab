// pfetch_c.c - Zero-dependency persistent Keep-Alive parallel HTTPS Range fetcher + in-process Q6_K transcoder.
//
// Uses runtime dlopen("libcurl.so.4") with persistent thread-local CURL* handles so 64 workers
// reuse warm TCP+TLS connections across the entire download (zero per-chunk curl/transcode process
// spawns, zero Python pipe copies, zero GIL, saturating Colab G4's ~4.5-4.8 GB/s NIC ceiling).
//
// Build: gcc -O3 -march=native -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror pfetch_c.c -ldl -lpthread -lm -o pfetch_c
// Usage: pfetch_c PLAN_TSV [--workers 64] [--chunk-mb 64] [--log FILE] [--tag NAME]
// PLAN_TSV columns (tab-separated):
//   url \t hdr_file \t dest_path \t dest_size(-1=none) \t src_off \t dest_off \t size \t mode(raw|q6k_to_q5k|q6k_to_q4k)
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "engram_transcode_core.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef void CURL;
struct curl_slist;

enum {
    P_CURL_GLOBAL_DEFAULT = 3,
    P_CURLOPT_WRITEDATA = 10001,
    P_CURLOPT_URL = 10002,
    P_CURLOPT_RANGE = 10007,
    P_CURLOPT_USERAGENT = 10018,
    P_CURLOPT_HTTPHEADER = 10023,
    P_CURLOPT_WRITEFUNCTION = 20011,
    P_CURLOPT_TIMEOUT = 13,
    P_CURLOPT_LOW_SPEED_LIMIT = 19,
    P_CURLOPT_LOW_SPEED_TIME = 20,
    P_CURLOPT_FAILONERROR = 45,
    P_CURLOPT_FOLLOWLOCATION = 52,
    P_CURLOPT_MAXREDIRS = 68,
    P_CURLOPT_CONNECTTIMEOUT = 78,
    P_CURLOPT_HTTP_VERSION = 84,
    P_CURLOPT_BUFFERSIZE = 98,
    P_CURLOPT_NOSIGNAL = 99,
    P_CURLOPT_TCP_NODELAY = 121,
    P_CURLOPT_TCP_KEEPALIVE = 213,
    P_CURL_HTTP_VERSION_1_1 = 2,
    P_CURLINFO_RESPONSE_CODE = 0x200002,
    P_CURLINFO_REDIRECT_URL = 0x10001F,
};

typedef int (*fn_curl_global_init)(long);
typedef CURL *(*fn_curl_easy_init)(void);
typedef int (*fn_curl_easy_setopt)(CURL *, int, ...);
typedef int (*fn_curl_easy_perform)(CURL *);
typedef int (*fn_curl_easy_getinfo)(CURL *, int, ...);
typedef void (*fn_curl_easy_cleanup)(CURL *);
typedef void (*fn_curl_easy_reset)(CURL *);
typedef struct curl_slist *(*fn_curl_slist_append)(struct curl_slist *, const char *);
typedef void (*fn_curl_slist_free_all)(struct curl_slist *);

static struct {
    void *dl;
    fn_curl_global_init global_init;
    fn_curl_easy_init easy_init;
    fn_curl_easy_setopt easy_setopt;
    fn_curl_easy_perform easy_perform;
    fn_curl_easy_getinfo easy_getinfo;
    fn_curl_easy_cleanup easy_cleanup;
    fn_curl_easy_reset easy_reset;
    fn_curl_slist_append slist_append;
    fn_curl_slist_free_all slist_free_all;
} g_curl;

static bool init_libcurl(void) {
    g_curl.dl = dlopen("libcurl.so.4", RTLD_LAZY | RTLD_LOCAL);
    if (!g_curl.dl) g_curl.dl = dlopen("libcurl.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_curl.dl) {
        fprintf(stderr, "pfetch_c: dlopen(libcurl.so.4) failed: %s\n", dlerror());
        return false;
    }
    g_curl.global_init = dlsym(g_curl.dl, "curl_global_init");
    g_curl.easy_init = dlsym(g_curl.dl, "curl_easy_init");
    g_curl.easy_setopt = dlsym(g_curl.dl, "curl_easy_setopt");
    g_curl.easy_perform = dlsym(g_curl.dl, "curl_easy_perform");
    g_curl.easy_getinfo = dlsym(g_curl.dl, "curl_easy_getinfo");
    g_curl.easy_cleanup = dlsym(g_curl.dl, "curl_easy_cleanup");
    g_curl.easy_reset = dlsym(g_curl.dl, "curl_easy_reset");
    g_curl.slist_append = dlsym(g_curl.dl, "curl_slist_append");
    g_curl.slist_free_all = dlsym(g_curl.dl, "curl_slist_free_all");
    if (!g_curl.global_init || !g_curl.easy_init || !g_curl.easy_setopt ||
        !g_curl.easy_perform || !g_curl.easy_getinfo || !g_curl.easy_cleanup ||
        !g_curl.easy_reset || !g_curl.slist_append || !g_curl.slist_free_all) {
        fprintf(stderr, "pfetch_c: missing symbols in libcurl\n");
        return false;
    }
    return g_curl.global_init(P_CURL_GLOBAL_DEFAULT) == 0;
}

static void trim_crlf(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) {
        s[--n] = '\0';
    }
}

static void url_origin(const char *url, char *out, size_t cap) {
    out[0] = '\0';
    const char *p = strstr(url, "://");
    if (!p) return;
    const char *slash = strchr(p + 3, '/');
    size_t len = slash ? (size_t)(slash - url) : strlen(url);
    if (len >= cap) len = cap - 1;
    memcpy(out, url, len);
    out[len] = '\0';
}

static int pwrite_exact(int fd, const uint8_t *buf, size_t n, uint64_t off) {
    size_t put = 0;
    while (put < n) {
        const ssize_t w = pwrite(fd, buf + put, n - put, (off_t)(off + put));
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        put += (size_t)w;
    }
    return 0;
}

static double now_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// ---- Shared URL cache (single-flight redirect + 403 refresh) ----
enum {
    MAX_URLS = 64,
    MAX_DESTS = 64,
    MAX_URL_LEN = 4096,
    MAX_HDR_LEN = 1024,
    RAW_BUF_BYTES = 4 << 20,
    TC_OUT_BATCH_ROWS = 2048,
};

typedef enum {
    TC_NONE = 0,
    TC_Q6K_TO_Q5K = 1,
    TC_Q6K_TO_Q4K = 2,
} TcMode;

typedef struct {
    char orig_url[MAX_URL_LEN];
    char hdr_file[1024];
    char auth_hdr[MAX_HDR_LEN];
    pthread_mutex_t mu;
    char resolved_url[MAX_URL_LEN];
    bool same_origin;
    uint64_t gen;
} UrlEntry;

typedef struct {
    char path[1024];
    int fd;
} DestEntry;

typedef struct {
    int url_idx;
    int dest_idx;
    uint64_t src_off;
    uint64_t dest_off;
    uint64_t size;
    TcMode mode;
} ChunkTask;

static UrlEntry g_urls[MAX_URLS];
static int g_n_urls = 0;
static DestEntry g_dests[MAX_DESTS];
static int g_n_dests = 0;

static ChunkTask *g_tasks = NULL;
static size_t g_n_tasks = 0;
static size_t g_cap_tasks = 0;
static _Atomic size_t g_next_task = 0;
static _Atomic uint64_t g_done_bytes = 0;
static _Atomic uint64_t g_errors = 0;
static _Atomic int g_active_workers = 0;

static pthread_mutex_t g_log_mu = PTHREAD_MUTEX_INITIALIZER;
static FILE *g_log_fp = NULL;
static const char *g_tag = "pfetch";

static void log_line(const char *msg) {
    pthread_mutex_lock(&g_log_mu);
    time_t t = time(NULL);
    struct tm tmv;
    localtime_r(&t, &tmv);
    char tbuf[16];
    strftime(tbuf, sizeof(tbuf), "%H:%M:%S", &tmv);
    fprintf(g_log_fp, "%s %s %s\n", tbuf, g_tag, msg);
    fflush(g_log_fp);
    pthread_mutex_unlock(&g_log_mu);
}

static void load_auth_hdr(const char *hdr_file, char *out, size_t cap) {
    out[0] = '\0';
    if (!hdr_file || !hdr_file[0]) return;
    FILE *f = fopen(hdr_file, "r");
    if (!f) return;
    char line[MAX_HDR_LEN];
    while (fgets(line, sizeof(line), f)) {
        trim_crlf(line);
        if (!line[0] || line[0] == '#') continue;
        if (strncasecmp(line, "Authorization:", 14) == 0) {
            snprintf(out, cap, "%s", line);
            break;
        }
        if (!strchr(line, ':')) {
            snprintf(out, cap, "Authorization: Bearer %.990s", line);
            break;
        }
    }
    fclose(f);
}

static int intern_url(const char *url, const char *hdr_file) {
    for (int i = 0; i < g_n_urls; ++i) {
        if (strcmp(g_urls[i].orig_url, url) == 0 && strcmp(g_urls[i].hdr_file, hdr_file) == 0) {
            return i;
        }
    }
    if (g_n_urls >= MAX_URLS) return -1;
    int idx = g_n_urls++;
    UrlEntry *u = &g_urls[idx];
    memset(u, 0, sizeof(*u));
    snprintf(u->orig_url, sizeof(u->orig_url), "%s", url);
    snprintf(u->hdr_file, sizeof(u->hdr_file), "%s", hdr_file);
    load_auth_hdr(hdr_file, u->auth_hdr, sizeof(u->auth_hdr));
    pthread_mutex_init(&u->mu, NULL);
    return idx;
}

static int ensure_dest_size(const char *path, int fd, int64_t dest_size) {
    if (dest_size < 0) return 0;
    struct stat st;
    if (fstat(fd, &st) != 0 || (int64_t)st.st_size != dest_size) {
        if (ftruncate(fd, (off_t)dest_size) != 0) {
            fprintf(stderr, "pfetch_c: ftruncate(%s, %" PRId64 "): %s\n", path, dest_size, strerror(errno));
            return -1;
        }
    }
    return 0;
}

static int intern_dest(const char *path, int64_t dest_size) {
    for (int i = 0; i < g_n_dests; ++i) {
        if (strcmp(g_dests[i].path, path) == 0) {
            if (ensure_dest_size(path, g_dests[i].fd, dest_size) != 0) return -1;
            return i;
        }
    }
    if (g_n_dests >= MAX_DESTS) return -1;
    int fd = open(path, O_WRONLY | O_CREAT, 0644);
    if (fd < 0) {
        fprintf(stderr, "pfetch_c: open(%s): %s\n", path, strerror(errno));
        return -1;
    }
    if (ensure_dest_size(path, fd, dest_size) != 0) {
        close(fd);
        return -1;
    }
    int idx = g_n_dests++;
    snprintf(g_dests[idx].path, sizeof(g_dests[idx].path), "%s", path);
    g_dests[idx].fd = fd;
    return idx;
}

static size_t discard_cb(char *ptr, size_t size, size_t nmemb, void *ud) {
    (void)ptr;
    (void)ud;
    return size * nmemb;
}

static void resolve_url(UrlEntry *u, uint64_t refresh_gen) {
    pthread_mutex_lock(&u->mu);
    if (u->gen > 0 && (refresh_gen == 0 || u->gen != refresh_gen)) {
        pthread_mutex_unlock(&u->mu);
        return;
    }
    char cur[MAX_URL_LEN];
    char orig_origin[256];
    url_origin(u->orig_url, orig_origin, sizeof(orig_origin));

    CURL *c = g_curl.easy_init();
    if (!c) {
        if (u->gen == 0) {
            snprintf(u->resolved_url, sizeof(u->resolved_url), "%s", u->orig_url);
            u->same_origin = true;
            u->gen = 1;
        }
        pthread_mutex_unlock(&u->mu);
        return;
    }

    bool ok = false;
    bool same_origin = true;
    for (int attempt = 0; attempt < 5 && !ok; ++attempt) {
        snprintf(cur, sizeof(cur), "%s", u->orig_url);
        same_origin = true;
        for (int hop = 0; hop < 10; ++hop) {
            g_curl.easy_reset(c);
            g_curl.easy_setopt(c, P_CURLOPT_URL, cur);
            g_curl.easy_setopt(c, P_CURLOPT_RANGE, "0-0");
            g_curl.easy_setopt(c, P_CURLOPT_USERAGENT, "basalt-pfetch/2.0");
            g_curl.easy_setopt(c, P_CURLOPT_WRITEFUNCTION, discard_cb);
            g_curl.easy_setopt(c, P_CURLOPT_WRITEDATA, NULL);
            g_curl.easy_setopt(c, P_CURLOPT_FOLLOWLOCATION, 0L);
            g_curl.easy_setopt(c, P_CURLOPT_NOSIGNAL, 1L);
            g_curl.easy_setopt(c, P_CURLOPT_CONNECTTIMEOUT, 20L);
            g_curl.easy_setopt(c, P_CURLOPT_TIMEOUT, 30L);
            g_curl.easy_setopt(c, P_CURLOPT_HTTP_VERSION, (long)P_CURL_HTTP_VERSION_1_1);

            struct curl_slist *hdrs = NULL;
            if (same_origin && u->auth_hdr[0]) {
                hdrs = g_curl.slist_append(hdrs, u->auth_hdr);
                g_curl.easy_setopt(c, P_CURLOPT_HTTPHEADER, hdrs);
            }
            int rc = g_curl.easy_perform(c);
            long code = 0;
            char *redir = NULL;
            if (rc == 0) {
                g_curl.easy_getinfo(c, P_CURLINFO_RESPONSE_CODE, &code);
                g_curl.easy_getinfo(c, P_CURLINFO_REDIRECT_URL, &redir);
            }
            if (hdrs) g_curl.slist_free_all(hdrs);
            if (rc != 0) break;
            if ((code == 301 || code == 302 || code == 303 || code == 307 || code == 308) && redir && redir[0]) {
                char next_url[MAX_URL_LEN];
                char next_origin[256];
                snprintf(next_url, sizeof(next_url), "%s", redir);
                url_origin(next_url, next_origin, sizeof(next_origin));
                if (orig_origin[0] && next_origin[0] && strcasecmp(orig_origin, next_origin) != 0) {
                    same_origin = false;
                }
                snprintf(cur, sizeof(cur), "%s", next_url);
                continue;
            }
            if (code == 200 || code == 206) {
                ok = true;
                break;
            }
            break;
        }
        if (!ok && attempt + 1 < 5) {
            sleep((unsigned)(1u << attempt));
        }
    }
    g_curl.easy_cleanup(c);

    if (ok) {
        snprintf(u->resolved_url, sizeof(u->resolved_url), "%s", cur);
        u->same_origin = same_origin;
        u->gen++;
    } else if (u->gen == 0) {
        snprintf(u->resolved_url, sizeof(u->resolved_url), "%s", u->orig_url);
        u->same_origin = true;
        u->gen = 1;
    }
    pthread_mutex_unlock(&u->mu);
}

// ---- Streaming write context (raw pwrite OR in-process Q6_K->Q5_K/Q4_K transcode) ----
typedef struct {
    int fd;
    TcMode mode;
    uint64_t expected_in;
    uint64_t got_in;
    uint64_t dest_off;
    uint64_t dst_written;
    bool err;

    // Raw staging buffer (4 MiB)
    uint8_t *raw_buf;
    size_t raw_used;

    // Transcode carry + output batch buffer (reused per worker thread)
    uint8_t carry[Q6K_ROW_BYTES];
    size_t carry_used;
    uint8_t *tc_out;
    size_t tc_out_rows;
    size_t dst_row_bytes;
} StreamCtx;

static bool flush_raw(StreamCtx *ctx) {
    if (ctx->raw_used == 0) return true;
    if (pwrite_exact(ctx->fd, ctx->raw_buf, ctx->raw_used, ctx->dest_off + ctx->dst_written) != 0) {
        ctx->err = true;
        return false;
    }
    ctx->dst_written += ctx->raw_used;
    ctx->raw_used = 0;
    return true;
}

static bool flush_tc(StreamCtx *ctx) {
    if (ctx->tc_out_rows == 0) return true;
    const size_t nbytes = ctx->tc_out_rows * ctx->dst_row_bytes;
    if (pwrite_exact(ctx->fd, ctx->tc_out, nbytes, ctx->dest_off + ctx->dst_written) != 0) {
        ctx->err = true;
        return false;
    }
    ctx->dst_written += nbytes;
    ctx->tc_out_rows = 0;
    return true;
}

static inline bool transcode_one_row(StreamCtx *ctx, const uint8_t *src_row) {
    float tmp[ROW_VALUES];
    dequantize_q6_k(src_row, tmp);
    quantize_k_row(tmp, ctx->tc_out + ctx->tc_out_rows * ctx->dst_row_bytes, ctx->mode == TC_Q6K_TO_Q5K);
    ctx->tc_out_rows++;
    if (ctx->tc_out_rows == TC_OUT_BATCH_ROWS) {
        return flush_tc(ctx);
    }
    return true;
}

static size_t stream_write_cb(char *ptr, size_t size, size_t nmemb, void *userdata) {
    StreamCtx *ctx = (StreamCtx *)userdata;
    const size_t n = size * nmemb;
    if (n == 0) return 0;
    if (ctx->err || ctx->got_in + n > ctx->expected_in) {
        ctx->err = true;
        return 0;
    }
    const uint8_t *p = (const uint8_t *)ptr;
    size_t rem = n;

    if (ctx->mode == TC_NONE) {
        while (rem > 0) {
            size_t space = (size_t)RAW_BUF_BYTES - ctx->raw_used;
            size_t take = rem < space ? rem : space;
            memcpy(ctx->raw_buf + ctx->raw_used, p, take);
            ctx->raw_used += take;
            p += take;
            rem -= take;
            if (ctx->raw_used == (size_t)RAW_BUF_BYTES && !flush_raw(ctx)) {
                return 0;
            }
        }
    } else {
        if (ctx->carry_used > 0) {
            size_t need = Q6K_ROW_BYTES - ctx->carry_used;
            size_t take = rem < need ? rem : need;
            memcpy(ctx->carry + ctx->carry_used, p, take);
            ctx->carry_used += take;
            p += take;
            rem -= take;
            if (ctx->carry_used == Q6K_ROW_BYTES) {
                ctx->carry_used = 0;
                if (!transcode_one_row(ctx, ctx->carry)) return 0;
            }
        }
        while (rem >= Q6K_ROW_BYTES) {
            if (!transcode_one_row(ctx, p)) return 0;
            p += Q6K_ROW_BYTES;
            rem -= Q6K_ROW_BYTES;
        }
        if (rem > 0) {
            memcpy(ctx->carry, p, rem);
            ctx->carry_used = rem;
        }
    }

    ctx->got_in += n;
    atomic_fetch_add_explicit(&g_done_bytes, (uint64_t)n, memory_order_relaxed);
    return n;
}

static void *worker_main(void *arg) {
    (void)arg;
    CURL *c = g_curl.easy_init();
    uint8_t *raw_buf = (uint8_t *)malloc(RAW_BUF_BYTES);
    uint8_t *tc_out = (uint8_t *)malloc((size_t)TC_OUT_BATCH_ROWS * Q5K_ROW_BYTES);
    if (!c || !raw_buf || !tc_out) {
        if (c) g_curl.easy_cleanup(c);
        free(raw_buf);
        free(tc_out);
        atomic_fetch_add(&g_errors, 1);
        atomic_fetch_sub(&g_active_workers, 1);
        return NULL;
    }

    for (;;) {
        const size_t ti = atomic_fetch_add(&g_next_task, 1);
        if (ti >= g_n_tasks) break;
        const ChunkTask *t = &g_tasks[ti];
        UrlEntry *u = &g_urls[t->url_idx];
        const int fd = g_dests[t->dest_idx].fd;

        resolve_url(u, 0);

        char range_buf[64];
        snprintf(range_buf, sizeof(range_buf), "%" PRIu64 "-%" PRIu64, t->src_off, t->src_off + t->size - 1);

        bool ok = false;
        for (int attempt = 0; attempt < 8; ++attempt) {
            char cur_url[MAX_URL_LEN];
            bool same_origin = false;
            uint64_t gen = 0;
            pthread_mutex_lock(&u->mu);
            snprintf(cur_url, sizeof(cur_url), "%s", u->resolved_url);
            same_origin = u->same_origin;
            gen = u->gen;
            pthread_mutex_unlock(&u->mu);

            StreamCtx ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.fd = fd;
            ctx.mode = t->mode;
            ctx.expected_in = t->size;
            ctx.dest_off = t->dest_off;
            ctx.raw_buf = raw_buf;
            ctx.tc_out = tc_out;
            ctx.dst_row_bytes = (t->mode == TC_Q6K_TO_Q5K) ? Q5K_ROW_BYTES : Q4K_ROW_BYTES;

            const bool attach_auth = same_origin && u->auth_hdr[0] != '\0';
            g_curl.easy_reset(c);
            g_curl.easy_setopt(c, P_CURLOPT_URL, cur_url);
            g_curl.easy_setopt(c, P_CURLOPT_RANGE, range_buf);
            g_curl.easy_setopt(c, P_CURLOPT_USERAGENT, "basalt-pfetch/2.0");
            g_curl.easy_setopt(c, P_CURLOPT_WRITEFUNCTION, stream_write_cb);
            g_curl.easy_setopt(c, P_CURLOPT_WRITEDATA, &ctx);
            g_curl.easy_setopt(c, P_CURLOPT_FAILONERROR, 1L);
            g_curl.easy_setopt(c, P_CURLOPT_FOLLOWLOCATION, attach_auth ? 0L : 1L);
            g_curl.easy_setopt(c, P_CURLOPT_MAXREDIRS, 6L);
            g_curl.easy_setopt(c, P_CURLOPT_NOSIGNAL, 1L);
            g_curl.easy_setopt(c, P_CURLOPT_CONNECTTIMEOUT, 20L);
            g_curl.easy_setopt(c, P_CURLOPT_LOW_SPEED_LIMIT, 1000000L);
            g_curl.easy_setopt(c, P_CURLOPT_LOW_SPEED_TIME, 30L);
            g_curl.easy_setopt(c, P_CURLOPT_TCP_KEEPALIVE, 1L);
            g_curl.easy_setopt(c, P_CURLOPT_TCP_NODELAY, 1L);
            g_curl.easy_setopt(c, P_CURLOPT_BUFFERSIZE, 524288L);
            g_curl.easy_setopt(c, P_CURLOPT_HTTP_VERSION, (long)P_CURL_HTTP_VERSION_1_1);

            struct curl_slist *hdrs = NULL;
            if (attach_auth) {
                hdrs = g_curl.slist_append(hdrs, u->auth_hdr);
                g_curl.easy_setopt(c, P_CURLOPT_HTTPHEADER, hdrs);
            }

            const int rc = g_curl.easy_perform(c);
            long code = 0;
            g_curl.easy_getinfo(c, P_CURLINFO_RESPONSE_CODE, &code);
            if (hdrs) g_curl.slist_free_all(hdrs);

            const bool status_ok = (code == 206 || (code == 200 && t->src_off == 0));
            bool flushed = false;
            if (rc == 0 && !ctx.err && status_ok && ctx.got_in == t->size) {
                flushed = (t->mode == TC_NONE) ? flush_raw(&ctx) : (ctx.carry_used == 0 && flush_tc(&ctx));
            }
            if (rc == 0 && !ctx.err && status_ok && flushed && ctx.got_in == t->size) {
                ok = true;
                break;
            }

            // Roll back partial progress counter so speed stats stay accurate on retry.
            if (ctx.got_in > 0) {
                atomic_fetch_sub_explicit(&g_done_bytes, ctx.got_in, memory_order_relaxed);
            }
            // Drop broken connection and recreate handle on error.
            g_curl.easy_cleanup(c);
            c = g_curl.easy_init();
            if (!c) break;

            if (code == 401 || code == 403 || code == 410 ||
                code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                resolve_url(u, gen);
            }
            if (attempt + 1 < 8) {
                unsigned sec = 1u << (attempt < 4 ? attempt : 4);
                sleep(sec);
            }
        }
        if (!ok) {
            atomic_fetch_add(&g_errors, 1);
        }
    }

    if (c) g_curl.easy_cleanup(c);
    free(raw_buf);
    free(tc_out);
    atomic_fetch_sub(&g_active_workers, 1);
    return NULL;
}

static bool push_task(ChunkTask task) {
    if (g_n_tasks == g_cap_tasks) {
        size_t ncap = g_cap_tasks ? g_cap_tasks * 2 : 1024;
        ChunkTask *nt = (ChunkTask *)realloc(g_tasks, ncap * sizeof(ChunkTask));
        if (!nt) return false;
        g_tasks = nt;
        g_cap_tasks = ncap;
    }
    g_tasks[g_n_tasks++] = task;
    return true;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s PLAN_TSV [--workers 64] [--chunk-mb 64] [--log FILE] [--tag NAME]\n", argv[0]);
        return 2;
    }
    const char *plan_path = argv[1];
    int workers = 64;
    int chunk_mb = 64;
    const char *log_path = NULL;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--workers") == 0 && i + 1 < argc) workers = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chunk-mb") == 0 && i + 1 < argc) chunk_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--log") == 0 && i + 1 < argc) log_path = argv[++i];
        else if (strcmp(argv[i], "--tag") == 0 && i + 1 < argc) g_tag = argv[++i];
    }
    if (workers < 1) workers = 1;
    if (workers > 128) workers = 128;
    if (chunk_mb < 1) chunk_mb = 1;

    if (!init_libcurl()) return 125;
    init_fp16_lut();

    g_log_fp = log_path ? fopen(log_path, "a") : stdout;
    if (!g_log_fp) {
        perror(log_path);
        return 1;
    }

    FILE *pf = fopen(plan_path, "r");
    if (!pf) {
        perror(plan_path);
        return 1;
    }

    const uint64_t base_chunk = (uint64_t)chunk_mb << 20;
    uint64_t total_bytes = 0;
    char line[8192];
    while (fgets(line, sizeof(line), pf)) {
        trim_crlf(line);
        if (!line[0] || line[0] == '#') continue;
        char *cols[8];
        int nc = 0;
        char *p = line;
        while (nc < 8) {
            cols[nc++] = p;
            char *tab = strchr(p, '\t');
            if (!tab) break;
            *tab = '\0';
            p = tab + 1;
        }
        if (nc != 8) {
            fprintf(stderr, "pfetch_c: malformed plan line (expected 8 cols, got %d)\n", nc);
            fclose(pf);
            return 2;
        }
        const int u_idx = intern_url(cols[0], cols[1]);
        const int64_t dest_size = strtoll(cols[3], NULL, 10);
        const int d_idx = intern_dest(cols[2], dest_size);
        if (u_idx < 0 || d_idx < 0) {
            fclose(pf);
            return 1;
        }
        const uint64_t src_off = strtoull(cols[4], NULL, 10);
        const uint64_t dest_off = strtoull(cols[5], NULL, 10);
        const uint64_t size = strtoull(cols[6], NULL, 10);
        TcMode mode = TC_NONE;
        if (strcmp(cols[7], "q6k_to_q5k") == 0) mode = TC_Q6K_TO_Q5K;
        else if (strcmp(cols[7], "q6k_to_q4k") == 0) mode = TC_Q6K_TO_Q4K;
        else if (strcmp(cols[7], "raw") != 0) {
            fprintf(stderr, "pfetch_c: unsupported mode %s\n", cols[7]);
            fclose(pf);
            return 2;
        }
        if (size == 0) continue;

        uint64_t j_chunk = base_chunk;
        size_t dst_rb = 0;
        if (mode != TC_NONE) {
            if (size % Q6K_ROW_BYTES != 0) {
                fprintf(stderr, "pfetch_c: transcode size %" PRIu64 " not divisible by %d\n", size, Q6K_ROW_BYTES);
                fclose(pf);
                return 2;
            }
            j_chunk = (base_chunk / Q6K_ROW_BYTES) * Q6K_ROW_BYTES;
            if (j_chunk < Q6K_ROW_BYTES) j_chunk = Q6K_ROW_BYTES;
            dst_rb = (mode == TC_Q6K_TO_Q5K) ? Q5K_ROW_BYTES : Q4K_ROW_BYTES;
        }

        for (uint64_t off = 0; off < size; off += j_chunk) {
            const uint64_t take = (size - off < j_chunk) ? (size - off) : j_chunk;
            const uint64_t d_off = (mode == TC_NONE)
                ? (dest_off + off)
                : (dest_off + (off / Q6K_ROW_BYTES) * (uint64_t)dst_rb);
            if (!push_task((ChunkTask){u_idx, d_idx, src_off + off, d_off, take, mode})) {
                fprintf(stderr, "pfetch_c: out of memory\n");
                fclose(pf);
                return 1;
            }
        }
        total_bytes += size;
    }
    fclose(pf);

    // Pre-resolve unique URLs once before spawning workers so all 64 start hammering the CDN immediately.
    for (int i = 0; i < g_n_urls; ++i) {
        resolve_url(&g_urls[i], 0);
    }

    int nw = workers;
    if ((size_t)nw > g_n_tasks) nw = (int)(g_n_tasks ? g_n_tasks : 1);
    atomic_store(&g_active_workers, nw);

    const double t0 = now_mono();
    pthread_t *tids = (pthread_t *)calloc((size_t)nw, sizeof(pthread_t));
    for (int i = 0; i < nw; ++i) {
        if (pthread_create(&tids[i], NULL, worker_main, NULL) != 0) {
            atomic_fetch_sub(&g_active_workers, 1);
            atomic_fetch_add(&g_errors, 1);
        }
    }

    double last_t = t0;
    uint64_t last_done = 0;
    while (atomic_load(&g_active_workers) > 0) {
        struct timespec sl = {0, 250000000L}; // 250ms
        nanosleep(&sl, NULL);
        const double now = now_mono();
        if (now - last_t >= 5.0) {
            const uint64_t cur = atomic_load_explicit(&g_done_bytes, memory_order_relaxed);
            char msg[256];
            snprintf(
                msg, sizeof(msg),
                "%.1f/%.1f GB, last 5 s %.0f MB/s, avg %.0f MB/s",
                (double)cur / 1e9, (double)total_bytes / 1e9,
                (double)(cur >= last_done ? cur - last_done : 0) / 1e6 / (now - last_t),
                (double)cur / 1e6 / fmax(now - t0, 1e-3)
            );
            log_line(msg);
            last_t = now;
            last_done = cur;
        }
    }

    for (int i = 0; i < nw; ++i) {
        if (tids[i]) pthread_join(tids[i], NULL);
    }
    free(tids);

    const double dt = fmax(now_mono() - t0, 1e-3);
    const uint64_t errs = atomic_load(&g_errors);
    const uint64_t final_done = atomic_load(&g_done_bytes);

    for (int i = 0; i < g_n_dests; ++i) {
        if (g_dests[i].fd >= 0) close(g_dests[i].fd);
    }
    free(g_tasks);

    char msg[256];
    if (errs > 0) {
        snprintf(msg, sizeof(msg), "FAILED %" PRIu64 " chunks", errs);
        log_line(msg);
        if (log_path) fclose(g_log_fp);
        return 1;
    }
    snprintf(
        msg, sizeof(msg),
        "DONE %.2f GB in %.1f s = %.0f MB/s (libcurl, w=%d, chunk=%dM)",
        (double)final_done / 1e9, dt, (double)final_done / 1e6 / dt, nw, chunk_mb
    );
    log_line(msg);
    if (log_path) fclose(g_log_fp);
    return 0;
}
