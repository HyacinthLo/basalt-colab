// basalt_vfile.c - Zero-dependency LD_PRELOAD virtual file shim for large .basalt packs.
// Supports local multi-region files (with optional FALLOC_FL_PUNCH_HOLE) and parallel
// persistent HTTPS Range streaming via runtime dlopen("libcurl.so.4").
//
// Build: gcc -O2 -Wall -Wextra -shared -fPIC basalt_vfile.c -o libbasalt_vfile.so -ldl -lpthread
#define _GNU_SOURCE
#define _LARGEFILE64_SOURCE

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

// ---- Runtime libcurl ABI (verified against libcurl.so.4 on x86_64) ----
typedef void CURL;
struct curl_slist;

enum {
    V_CURL_GLOBAL_DEFAULT = 3,
    V_CURLOPT_WRITEDATA = 10001,
    V_CURLOPT_URL = 10002,
    V_CURLOPT_RANGE = 10007,
    V_CURLOPT_USERAGENT = 10018,
    V_CURLOPT_HTTPHEADER = 10023,
    V_CURLOPT_WRITEFUNCTION = 20011,
    V_CURLOPT_TIMEOUT = 13,
    V_CURLOPT_LOW_SPEED_LIMIT = 19,
    V_CURLOPT_LOW_SPEED_TIME = 20,
    V_CURLOPT_NOBODY = 44,
    V_CURLOPT_FAILONERROR = 45,
    V_CURLOPT_FOLLOWLOCATION = 52,
    V_CURLOPT_MAXREDIRS = 68,
    V_CURLOPT_CONNECTTIMEOUT = 78,
    V_CURLOPT_HTTP_VERSION = 84,
    V_CURLOPT_BUFFERSIZE = 98,
    V_CURLOPT_NOSIGNAL = 99,
    V_CURLOPT_TCP_NODELAY = 121,
    V_CURLOPT_TCP_KEEPALIVE = 213,
    V_CURL_HTTP_VERSION_1_1 = 2,
    V_CURLINFO_RESPONSE_CODE = 0x200002,
    V_CURLINFO_REDIRECT_URL = 0x10001F,
};

typedef int (*fn_curl_global_init)(long);
typedef CURL* (*fn_curl_easy_init)(void);
typedef int (*fn_curl_easy_setopt)(CURL*, int, ...);
typedef int (*fn_curl_easy_perform)(CURL*);
typedef int (*fn_curl_easy_getinfo)(CURL*, int, ...);
typedef void (*fn_curl_easy_cleanup)(CURL*);
typedef void (*fn_curl_easy_reset)(CURL*);
typedef struct curl_slist* (*fn_curl_slist_append)(struct curl_slist*, const char*);
typedef void (*fn_curl_slist_free_all)(struct curl_slist*);

static struct {
    pthread_once_t once;
    bool ok;
    void* dl;
    fn_curl_global_init global_init;
    fn_curl_easy_init easy_init;
    fn_curl_easy_setopt easy_setopt;
    fn_curl_easy_perform easy_perform;
    fn_curl_easy_getinfo easy_getinfo;
    fn_curl_easy_cleanup easy_cleanup;
    fn_curl_easy_reset easy_reset;
    fn_curl_slist_append slist_append;
    fn_curl_slist_free_all slist_free_all;
} g_curl = {PTHREAD_ONCE_INIT, false, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL};

// ---- Real libc function pointers ----
static int (*real_open)(const char*, int, ...) = NULL;
static int (*real_open64)(const char*, int, ...) = NULL;
static int (*real_openat)(int, const char*, int, ...) = NULL;
static int (*real_openat64)(int, const char*, int, ...) = NULL;
static int (*real_close)(int) = NULL;
static ssize_t (*real_pread)(int, void*, size_t, off_t) = NULL;
static ssize_t (*real_pread64)(int, void*, size_t, off64_t) = NULL;
static ssize_t (*real_read)(int, void*, size_t) = NULL;
static off_t (*real_lseek)(int, off_t, int) = NULL;
static off64_t (*real_lseek64)(int, off64_t, int) = NULL;
static int (*real_dup)(int) = NULL;
static int (*real_dup2)(int, int) = NULL;
static int (*real_dup3)(int, int, int) = NULL;
static int (*real_fcntl)(int, int, ...) = NULL;
static int (*real_stat)(const char*, struct stat*) = NULL;
static int (*real_stat64)(const char*, struct stat64*) = NULL;
static int (*real_lstat)(const char*, struct stat*) = NULL;
static int (*real_lstat64)(const char*, struct stat64*) = NULL;
static int (*real_fstat)(int, struct stat*) = NULL;
static int (*real_fstat64)(int, struct stat64*) = NULL;
static int (*real_xstat)(int, const char*, struct stat*) = NULL;
static int (*real_xstat64)(int, const char*, struct stat64*) = NULL;
static int (*real_lxstat)(int, const char*, struct stat*) = NULL;
static int (*real_lxstat64)(int, const char*, struct stat64*) = NULL;
static int (*real_fxstat)(int, int, struct stat*) = NULL;
static int (*real_fxstat64)(int, int, struct stat64*) = NULL;
static int (*real_fstatat)(int, const char*, struct stat*, int) = NULL;
static int (*real_fstatat64)(int, const char*, struct stat64*, int) = NULL;
static int (*real_newfstatat)(int, const char*, struct stat*, int) = NULL;
static int (*real_statx)(int, const char*, int, unsigned int, struct statx*) = NULL;
static int (*real_posix_fadvise)(int, off_t, off_t, int) = NULL;
static int (*real_posix_fadvise64)(int, off64_t, off64_t, int) = NULL;
static void* (*real_mmap)(void*, size_t, int, int, int, off_t) = NULL;
static void* (*real_mmap64)(void*, size_t, int, int, int, off64_t) = NULL;

static pthread_once_t g_syms_once = PTHREAD_ONCE_INIT;

static void resolve_libc_syms(void) {
    real_open = dlsym(RTLD_NEXT, "open");
    real_open64 = dlsym(RTLD_NEXT, "open64");
    real_openat = dlsym(RTLD_NEXT, "openat");
    real_openat64 = dlsym(RTLD_NEXT, "openat64");
    real_close = dlsym(RTLD_NEXT, "close");
    real_pread = dlsym(RTLD_NEXT, "pread");
    real_pread64 = dlsym(RTLD_NEXT, "pread64");
    real_read = dlsym(RTLD_NEXT, "read");
    real_lseek = dlsym(RTLD_NEXT, "lseek");
    real_lseek64 = dlsym(RTLD_NEXT, "lseek64");
    real_dup = dlsym(RTLD_NEXT, "dup");
    real_dup2 = dlsym(RTLD_NEXT, "dup2");
    real_dup3 = dlsym(RTLD_NEXT, "dup3");
    real_fcntl = dlsym(RTLD_NEXT, "fcntl");
    real_stat = dlsym(RTLD_NEXT, "stat");
    real_stat64 = dlsym(RTLD_NEXT, "stat64");
    real_lstat = dlsym(RTLD_NEXT, "lstat");
    real_lstat64 = dlsym(RTLD_NEXT, "lstat64");
    real_fstat = dlsym(RTLD_NEXT, "fstat");
    real_fstat64 = dlsym(RTLD_NEXT, "fstat64");
    real_xstat = dlsym(RTLD_NEXT, "__xstat");
    real_xstat64 = dlsym(RTLD_NEXT, "__xstat64");
    real_lxstat = dlsym(RTLD_NEXT, "__lxstat");
    real_lxstat64 = dlsym(RTLD_NEXT, "__lxstat64");
    real_fxstat = dlsym(RTLD_NEXT, "__fxstat");
    real_fxstat64 = dlsym(RTLD_NEXT, "__fxstat64");
    real_fstatat = dlsym(RTLD_NEXT, "fstatat");
    real_fstatat64 = dlsym(RTLD_NEXT, "fstatat64");
    real_newfstatat = dlsym(RTLD_NEXT, "newfstatat");
    real_statx = dlsym(RTLD_NEXT, "statx");
    real_posix_fadvise = dlsym(RTLD_NEXT, "posix_fadvise");
    real_posix_fadvise64 = dlsym(RTLD_NEXT, "posix_fadvise64");
    real_mmap = dlsym(RTLD_NEXT, "mmap");
    real_mmap64 = dlsym(RTLD_NEXT, "mmap64");
}

static inline void ensure_syms(void) {
    pthread_once(&g_syms_once, resolve_libc_syms);
}

// ---- Virtual file configuration & regions ----
enum {
    MAX_REGIONS = 64,
    MAX_OVERLAYS = 512,
    MAX_OVERLAY_FILES = 16,
    MAX_VFDS = 8192,
    MAX_CURL_POOL = 64,
    MAX_PATH_LEN = 1024,
    MAX_URL_LEN = 4096,
};

typedef enum {
    REG_MAP = 1,
    REG_HTTP = 2,
} RegionKind;

typedef struct PrefetchState PrefetchState;

typedef struct {
    char path[MAX_PATH_LEN];
    pthread_mutex_t mu;
    _Atomic int fd;
} OverlayFile;

typedef struct {
    uint64_t voff;
    uint64_t len;
    uint64_t foff;
    int file_idx;
} OverlayRange;

typedef struct {
    RegionKind kind;
    uint64_t off;
    uint64_t len;
    char target[MAX_URL_LEN];
    // MAP runtime state
    pthread_mutex_t map_mu;
    _Atomic int map_fd;
    // HTTP runtime state
    pthread_mutex_t url_mu;
    char resolved_url[MAX_URL_LEN];
    uint64_t resolved_gen;
    time_t resolved_at;
    bool resolved_same_origin;
    // Sliding-window prefetcher (lazily initialized on first HTTP pread)
    pthread_mutex_t pf_mu;
    PrefetchState* pf;
} Region;

static pthread_once_t g_cfg_once = PTHREAD_ONCE_INIT;
static bool g_enabled = false;
static bool g_log = false;
static char g_vpath[MAX_PATH_LEN] = {0};
static uint64_t g_total_size = 0;
static int g_subconns = 1;
static bool g_prefetch_env = false;
static int g_prefetch_workers = 0;
static int g_prefetch_chunk_mb = 32;
static int g_prefetch_slots = 96;
static uint64_t g_prefetch_min_bytes = 256ull << 20;
static double g_hedge_after_s = 2.0;
static char g_auth_header[1024] = {0};
static Region g_regions[MAX_REGIONS];
static int g_n_regions = 0;
static OverlayFile g_ov_files[MAX_OVERLAY_FILES];
static int g_n_ov_files = 0;
static OverlayRange g_overlays[MAX_OVERLAYS];
static int g_n_overlays = 0;

static pthread_mutex_t g_vfd_mu = PTHREAD_MUTEX_INITIALIZER;
typedef struct {
    bool active;
    uint64_t pos;
} VfdEntry;
static VfdEntry g_vfds[MAX_VFDS];

// Warm CURL* handle pool
static pthread_mutex_t g_pool_mu = PTHREAD_MUTEX_INITIALIZER;
static CURL* g_curl_pool[MAX_CURL_POOL];
static int g_curl_pool_n = 0;

static void vlog(const char* fmt, ...) {
    if (!g_log) return;
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "[basalt_vfile] ");
    vfprintf(stderr, fmt, ap);
    fprintf(stderr, "\n");
    va_end(ap);
}

static void trim_crlf(char* s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' ' || s[n - 1] == '\t')) {
        s[--n] = '\0';
    }
}

static void load_auth_file(const char* path) {
    int fd = real_open(path, O_RDONLY);
    if (fd < 0) return;
    char buf[1024];
    ssize_t n = real_read(fd, buf, sizeof(buf) - 1);
    real_close(fd);
    if (n <= 0) return;
    buf[n] = '\0';
    // Accept either raw "Authorization: Bearer ..." line or plain token line.
    char* nl = strchr(buf, '\n');
    if (nl) *nl = '\0';
    trim_crlf(buf);
    if (buf[0] == '\0') return;
    if (strncasecmp(buf, "Authorization:", 14) == 0) {
        snprintf(g_auth_header, sizeof(g_auth_header), "%.1023s", buf);
    } else {
        snprintf(g_auth_header, sizeof(g_auth_header), "Authorization: Bearer %.990s", buf);
    }
}

static void init_config_once(void) {
    ensure_syms();
    const char* log_env = getenv("BASALT_VFILE_LOG");
    if (log_env && log_env[0] == '1') g_log = true;

    const char* pf_env = getenv("BASALT_VFILE_PREFETCH");
    if (pf_env && strcmp(pf_env, "1") == 0) g_prefetch_env = true;
    const char* pf_min = getenv("BASALT_VFILE_PREFETCH_MIN_BYTES");
    if (pf_min && pf_min[0]) {
        g_prefetch_min_bytes = strtoull(pf_min, NULL, 10);
    }
    const char* hedge_env = getenv("BASALT_VFILE_HEDGE_MS");
    if (hedge_env && hedge_env[0]) {
        long hms = strtol(hedge_env, NULL, 10);
        if (hms <= 0) {
            g_hedge_after_s = 0.0;
        } else {
            if (hms < 50) hms = 50;
            if (hms > 30000) hms = 30000;
            g_hedge_after_s = (double) hms / 1000.0;
        }
    }

    const char* cfg_path = getenv("BASALT_VFILE_CONFIG");
    if (!cfg_path || !cfg_path[0]) return;

    int fd = real_open(cfg_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[basalt_vfile] ERROR: cannot open config %s: %s\n", cfg_path, strerror(errno));
        return;
    }
    char* raw = calloc(1, 262144);
    if (!raw) {
        real_close(fd);
        return;
    }
    size_t total = 0;
    while (total < 262143) {
        ssize_t r = real_read(fd, raw + total, 262143 - total);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        total += (size_t) r;
    }
    real_close(fd);
    raw[total] = '\0';

    char* saveptr = NULL;
    for (char* line = strtok_r(raw, "\n", &saveptr); line != NULL; line = strtok_r(NULL, "\n", &saveptr)) {
        trim_crlf(line);
        while (*line == ' ' || *line == '\t') ++line;
        if (*line == '\0' || *line == '#') continue;

        if (strncmp(line, "VPATH ", 6) == 0) {
            snprintf(g_vpath, sizeof(g_vpath), "%s", line + 6);
            trim_crlf(g_vpath);
        } else if (strncmp(line, "SIZE ", 5) == 0) {
            g_total_size = strtoull(line + 5, NULL, 10);
        } else if (strncmp(line, "SUBCONNS ", 9) == 0) {
            int sc = atoi(line + 9);
            if (sc >= 1 && sc <= 8) g_subconns = sc;
        } else if (strncmp(line, "PREFETCH ", 9) == 0) {
            int pw = 0, pcm = 0, ps = 0;
            if (sscanf(line + 9, "%d %d %d", &pw, &pcm, &ps) == 3) {
                if (pw < 1) pw = 1;
                if (pw > 128) pw = 128;
                if (pcm < 1) pcm = 1;
                if (pcm > 128) pcm = 128;
                if (ps < 4) ps = 4;
                if (ps > 256) ps = 256;
                g_prefetch_workers = pw;
                g_prefetch_chunk_mb = pcm;
                g_prefetch_slots = ps;
            }
        } else if (strncmp(line, "AUTH_FILE ", 10) == 0) {
            load_auth_file(line + 10);
        } else if (strncmp(line, "MAP ", 4) == 0 && g_n_regions < MAX_REGIONS) {
            uint64_t off = 0, len = 0;
            char path[MAX_URL_LEN];
            int cnt = sscanf(line + 4, "%" SCNu64 " %" SCNu64 " %4095s", &off, &len, path);
            if (cnt >= 3 && len > 0) {
                Region* r = &g_regions[g_n_regions++];
                memset(r, 0, sizeof(*r));
                r->kind = REG_MAP;
                r->off = off;
                r->len = len;
                snprintf(r->target, sizeof(r->target), "%s", path);
                pthread_mutex_init(&r->map_mu, NULL);
                atomic_init(&r->map_fd, -1);
            }
        } else if (strncmp(line, "HTTP ", 5) == 0 && g_n_regions < MAX_REGIONS) {
            uint64_t off = 0, len = 0;
            char url[MAX_URL_LEN];
            int cnt = sscanf(line + 5, "%" SCNu64 " %" SCNu64 " %4095s", &off, &len, url);
            if (cnt == 3 && len > 0) {
                Region* r = &g_regions[g_n_regions++];
                memset(r, 0, sizeof(*r));
                r->kind = REG_HTTP;
                r->off = off;
                r->len = len;
                snprintf(r->target, sizeof(r->target), "%s", url);
                pthread_mutex_init(&r->url_mu, NULL);
                pthread_mutex_init(&r->pf_mu, NULL);
            }
        } else if (strncmp(line, "OVERLAY ", 8) == 0 && g_n_overlays < MAX_OVERLAYS) {
            uint64_t voff = 0, len = 0, foff = 0;
            char path[MAX_PATH_LEN];
            int cnt = sscanf(line + 8, "%" SCNu64 " %" SCNu64 " %" SCNu64 " %1023s", &voff, &len, &foff, path);
            if (cnt == 4 && len > 0) {
                int fidx = -1;
                for (int i = 0; i < g_n_ov_files; ++i) {
                    if (strcmp(g_ov_files[i].path, path) == 0) {
                        fidx = i;
                        break;
                    }
                }
                if (fidx < 0 && g_n_ov_files < MAX_OVERLAY_FILES) {
                    fidx = g_n_ov_files++;
                    OverlayFile* of = &g_ov_files[fidx];
                    memset(of, 0, sizeof(*of));
                    snprintf(of->path, sizeof(of->path), "%s", path);
                    pthread_mutex_init(&of->mu, NULL);
                    atomic_init(&of->fd, -1);
                }
                if (fidx >= 0) {
                    OverlayRange* ov = &g_overlays[g_n_overlays++];
                    ov->voff = voff;
                    ov->len = len;
                    ov->foff = foff;
                    ov->file_idx = fidx;
                }
            }
        }
    }
    free(raw);

    // Insertion-sort overlays ascending by virtual offset for fast lookup in vfile_pread_impl.
    for (int i = 1; i < g_n_overlays; ++i) {
        OverlayRange key = g_overlays[i];
        int j = i - 1;
        while (j >= 0 && g_overlays[j].voff > key.voff) {
            g_overlays[j + 1] = g_overlays[j];
            --j;
        }
        g_overlays[j + 1] = key;
    }

    if (g_vpath[0] != '\0' && g_total_size > 0 && g_n_regions > 0) {
        g_enabled = true;
        vlog("enabled vpath=%s size=%" PRIu64 " regions=%d overlays=%d subconns=%d prefetch=%d(%dw,%dM,%ds)",
             g_vpath, g_total_size, g_n_regions, g_n_overlays, g_subconns,
             (int) (g_prefetch_env && g_prefetch_workers > 0),
             g_prefetch_workers, g_prefetch_chunk_mb, g_prefetch_slots);
    }
}

static inline void ensure_init(void) {
    ensure_syms();
    pthread_once(&g_cfg_once, init_config_once);
}

// ---- Lazy libcurl initialization ----
static void init_curl_once(void) {
    g_curl.dl = dlopen("libcurl.so.4", RTLD_LAZY | RTLD_LOCAL);
    if (!g_curl.dl) g_curl.dl = dlopen("libcurl.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_curl.dl) {
        fprintf(stderr, "[basalt_vfile] ERROR: dlopen(libcurl.so.4) failed: %s\n", dlerror());
        return;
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
        fprintf(stderr, "[basalt_vfile] ERROR: missing symbols in libcurl.so.4\n");
        return;
    }
    if (g_curl.global_init(V_CURL_GLOBAL_DEFAULT) != 0) {
        fprintf(stderr, "[basalt_vfile] ERROR: curl_global_init failed\n");
        return;
    }
    g_curl.ok = true;
    vlog("libcurl.so.4 loaded dynamically");
}

static CURL* pool_acquire_curl(void) {
    pthread_mutex_lock(&g_pool_mu);
    CURL* c = NULL;
    if (g_curl_pool_n > 0) {
        c = g_curl_pool[--g_curl_pool_n];
    }
    pthread_mutex_unlock(&g_pool_mu);
    if (!c) {
        c = g_curl.easy_init();
    } else {
        g_curl.easy_reset(c);
    }
    return c;
}

static void pool_release_curl(CURL* c, bool broken) {
    if (!c) return;
    if (broken) {
        g_curl.easy_cleanup(c);
        return;
    }
    pthread_mutex_lock(&g_pool_mu);
    if (g_curl_pool_n < MAX_CURL_POOL) {
        g_curl_pool[g_curl_pool_n++] = c;
        c = NULL;
    }
    pthread_mutex_unlock(&g_pool_mu);
    if (c) g_curl.easy_cleanup(c);
}

// Extract "scheme://host[:port]" prefix for same-origin Authorization check.
static void url_origin(const char* url, char* out, size_t cap) {
    out[0] = '\0';
    const char* p = strstr(url, "://");
    if (!p) return;
    const char* host_start = p + 3;
    const char* slash = strchr(host_start, '/');
    size_t len = slash ? (size_t) (slash - url) : strlen(url);
    if (len >= cap) len = cap - 1;
    memcpy(out, url, len);
    out[len] = '\0';
}

static size_t curl_discard_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    (void) ptr;
    (void) userdata;
    return size * nmemb;
}

// Resolve HTTP 30x redirects (e.g. HF -> presigned CDN), stripping Authorization cross-origin.
static bool resolve_http_region(Region* reg, uint64_t expected_gen) {
    pthread_mutex_lock(&reg->url_mu);
    time_t now = time(NULL);
    if (reg->resolved_url[0] != '\0' && reg->resolved_gen != expected_gen) {
        // Another thread already refreshed the URL.
        pthread_mutex_unlock(&reg->url_mu);
        return true;
    }
    if (expected_gen == 0 && reg->resolved_url[0] != '\0' && (now - reg->resolved_at) < 1800) {
        pthread_mutex_unlock(&reg->url_mu);
        return true;
    }

    char cur[MAX_URL_LEN];
    snprintf(cur, sizeof(cur), "%s", reg->target);
    char orig_origin[256];
    url_origin(reg->target, orig_origin, sizeof(orig_origin));
    bool same_origin = true;

    CURL* c = g_curl.easy_init();
    if (!c) {
        pthread_mutex_unlock(&reg->url_mu);
        return false;
    }

    bool ok = false;
    bool use_get_probe = false;
    for (int hop = 0; hop < 8; ++hop) {
        g_curl.easy_reset(c);
        g_curl.easy_setopt(c, V_CURLOPT_URL, cur);
        if (use_get_probe) {
            g_curl.easy_setopt(c, V_CURLOPT_RANGE, "0-0");
            g_curl.easy_setopt(c, V_CURLOPT_WRITEFUNCTION, curl_discard_cb);
            g_curl.easy_setopt(c, V_CURLOPT_WRITEDATA, NULL);
        } else {
            g_curl.easy_setopt(c, V_CURLOPT_NOBODY, 1L);
        }
        g_curl.easy_setopt(c, V_CURLOPT_FOLLOWLOCATION, 0L);
        g_curl.easy_setopt(c, V_CURLOPT_NOSIGNAL, 1L);
        g_curl.easy_setopt(c, V_CURLOPT_CONNECTTIMEOUT, 15L);
        g_curl.easy_setopt(c, V_CURLOPT_TIMEOUT, 30L);
        g_curl.easy_setopt(c, V_CURLOPT_HTTP_VERSION, (long) V_CURL_HTTP_VERSION_1_1);

        struct curl_slist* hdrs = NULL;
        if (same_origin && g_auth_header[0] != '\0') {
            hdrs = g_curl.slist_append(hdrs, g_auth_header);
            g_curl.easy_setopt(c, V_CURLOPT_HTTPHEADER, hdrs);
        }

        int rc = g_curl.easy_perform(c);
        long code = 0;
        char* redir = NULL;
        if (rc == 0) {
            g_curl.easy_getinfo(c, V_CURLINFO_RESPONSE_CODE, &code);
            g_curl.easy_getinfo(c, V_CURLINFO_REDIRECT_URL, &redir);
        }
        if (hdrs) g_curl.slist_free_all(hdrs);

        if (rc != 0) break;
        if (!use_get_probe && (code == 405 || code == 501)) {
            use_get_probe = true;
            hop--;
            continue;
        }
        if ((code == 301 || code == 302 || code == 303 || code == 307 || code == 308) && redir && redir[0]) {
            char next_url[MAX_URL_LEN];
            snprintf(next_url, sizeof(next_url), "%s", redir);
            char next_origin[256];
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
    g_curl.easy_cleanup(c);

    if (ok) {
        snprintf(reg->resolved_url, sizeof(reg->resolved_url), "%s", cur);
        reg->resolved_same_origin = same_origin;
        reg->resolved_at = time(NULL);
        reg->resolved_gen++;
        vlog("resolved HTTP region gen=%" PRIu64 " same_origin=%d", reg->resolved_gen, (int) same_origin);
    } else if (reg->resolved_url[0] == '\0') {
        // Fallback: keep target URL; http_fetch_single disables FOLLOWLOCATION while auth is attached.
        snprintf(reg->resolved_url, sizeof(reg->resolved_url), "%s", reg->target);
        reg->resolved_same_origin = true;
        reg->resolved_at = time(NULL);
        reg->resolved_gen++;
        ok = true;
    }
    pthread_mutex_unlock(&reg->url_mu);
    return ok;
}

typedef struct {
    uint8_t* dst;
    size_t want;
    size_t got;
    bool overflow;
} WriteCtx;

static size_t curl_write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    WriteCtx* ctx = (WriteCtx*) userdata;
    size_t bytes = size * nmemb;
    if (bytes == 0) return 0;
    if (ctx->got + bytes > ctx->want) {
        ctx->overflow = true;
        return 0;
    }
    memcpy(ctx->dst + ctx->got, ptr, bytes);
    ctx->got += bytes;
    return bytes;
}

static double vfile_now_mono(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static bool http_fetch_with_handle(CURL** cp, Region* reg, uint64_t off, uint8_t* dst, size_t len) {
    if (len == 0) return true;
    pthread_once(&g_curl.once, init_curl_once);
    if (!g_curl.ok) {
        errno = EIO;
        return false;
    }
    if (!resolve_http_region(reg, 0)) {
        errno = EIO;
        return false;
    }

    char range_buf[64];
    snprintf(range_buf, sizeof(range_buf), "%" PRIu64 "-%" PRIu64, off, off + (uint64_t) len - 1);

    const int max_attempts = 6;
    for (int attempt = 0; attempt < max_attempts; ++attempt) {
        char url[MAX_URL_LEN];
        uint64_t gen = 0;
        bool same_origin = false;
        pthread_mutex_lock(&reg->url_mu);
        snprintf(url, sizeof(url), "%s", reg->resolved_url);
        gen = reg->resolved_gen;
        same_origin = reg->resolved_same_origin;
        pthread_mutex_unlock(&reg->url_mu);

        if (!*cp) {
            *cp = g_curl.easy_init();
        } else {
            g_curl.easy_reset(*cp);
        }
        CURL* c = *cp;
        if (!c) {
            errno = ENOMEM;
            return false;
        }
        WriteCtx wctx = {dst, len, 0, false};
        bool attach_auth = same_origin && g_auth_header[0] != '\0';
        g_curl.easy_setopt(c, V_CURLOPT_URL, url);
        g_curl.easy_setopt(c, V_CURLOPT_RANGE, range_buf);
        g_curl.easy_setopt(c, V_CURLOPT_USERAGENT, "basalt-vfile/2.0");
        g_curl.easy_setopt(c, V_CURLOPT_WRITEFUNCTION, curl_write_cb);
        g_curl.easy_setopt(c, V_CURLOPT_WRITEDATA, &wctx);
        g_curl.easy_setopt(c, V_CURLOPT_FAILONERROR, 1L);
        // Never allow libcurl to follow redirects automatically while custom Authorization header is attached.
        g_curl.easy_setopt(c, V_CURLOPT_FOLLOWLOCATION, attach_auth ? 0L : 1L);
        g_curl.easy_setopt(c, V_CURLOPT_MAXREDIRS, 6L);
        g_curl.easy_setopt(c, V_CURLOPT_NOSIGNAL, 1L);
        g_curl.easy_setopt(c, V_CURLOPT_CONNECTTIMEOUT, 15L);
        g_curl.easy_setopt(c, V_CURLOPT_TIMEOUT, 120L);
        g_curl.easy_setopt(c, V_CURLOPT_LOW_SPEED_LIMIT, 65536L);
        g_curl.easy_setopt(c, V_CURLOPT_LOW_SPEED_TIME, 20L);
        g_curl.easy_setopt(c, V_CURLOPT_TCP_KEEPALIVE, 1L);
        g_curl.easy_setopt(c, V_CURLOPT_TCP_NODELAY, 1L);
        g_curl.easy_setopt(c, V_CURLOPT_BUFFERSIZE, 524288L);
        g_curl.easy_setopt(c, V_CURLOPT_HTTP_VERSION, (long) V_CURL_HTTP_VERSION_1_1);

        struct curl_slist* hdrs = NULL;
        if (attach_auth) {
            hdrs = g_curl.slist_append(hdrs, g_auth_header);
            g_curl.easy_setopt(c, V_CURLOPT_HTTPHEADER, hdrs);
        }

        int rc = g_curl.easy_perform(c);
        long code = 0;
        g_curl.easy_getinfo(c, V_CURLINFO_RESPONSE_CODE, &code);
        if (hdrs) g_curl.slist_free_all(hdrs);

        if (rc == 0 && (code == 206 || (code == 200 && off == 0)) && wctx.got == len && !wctx.overflow) {
            return true;
        }

        // Discard broken connection so the next attempt reconnects cleanly.
        g_curl.easy_cleanup(c);
        *cp = NULL;
        vlog("HTTP retry %d/%d off=%" PRIu64 " len=%zu rc=%d code=%ld got=%zu",
             attempt + 1, max_attempts, off, len, rc, code, wctx.got);

        if (code == 401 || code == 403 || code == 410 || code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
            resolve_http_region(reg, gen);
        }
        if (attempt + 1 < max_attempts) {
            struct timespec ts;
            long ms = 100L << (attempt < 4 ? attempt : 4);
            ts.tv_sec = ms / 1000;
            ts.tv_nsec = (ms % 1000) * 1000000L;
            nanosleep(&ts, NULL);
        }
    }
    fprintf(stderr, "[basalt_vfile] ERROR: HTTP Range failed after retries off=%" PRIu64 " len=%zu\n", off, len);
    errno = EIO;
    return false;
}

static bool http_fetch_single(Region* reg, uint64_t off, uint8_t* dst, size_t len) {
    if (len == 0) return true;
    pthread_once(&g_curl.once, init_curl_once);
    if (!g_curl.ok) {
        errno = EIO;
        return false;
    }
    CURL* c = pool_acquire_curl();
    bool ok = http_fetch_with_handle(&c, reg, off, dst, len);
    pool_release_curl(c, !ok || c == NULL);
    return ok;
}

// ---- Bounded sliding-window prefetcher (64 persistent Keep-Alive workers, auto-munmap when idle) ----
typedef enum {
    SLOT_EMPTY = 0,
    SLOT_LOADING = 1,
    SLOT_READY = 2,
    SLOT_FAILED = 3,
} SlotState;

typedef struct {
    uint64_t blk;
    uint64_t gen;
    size_t len;
    size_t consumed;
    uint64_t last_use;
    int readers;
    bool primary_busy;
    bool hedged;
    SlotState state;
    uint8_t* buf;
    uint8_t* hedge_win_buf;
} PrefetchSlot;

struct PrefetchState {
    Region* reg;
    pid_t owner_pid;
    int n_workers;
    size_t chunk_bytes;
    int n_slots;
    uint64_t total_blks;

    pthread_mutex_t mu;
    pthread_cond_t cv_workers;
    pthread_cond_t cv_readers;

    PrefetchSlot* slots;
    _Atomic bool workers_paused;
    int loading_cnt;
    int active_hedges;
    int active_readers;

    bool has_reader;
    uint64_t max_reader_blk;
    uint64_t next_spec_blk;
    uint64_t use_seq;
    uint64_t slot_gen;
    bool last_blk_touched;
    _Atomic bool initial_pass_done;

    uint64_t* demand_q;
    int demand_cap;
    int demand_head;
    int demand_len;

    double first_read_mono;
    double last_read_mono;
    double last_progress_mono;
    uint64_t last_progress_bytes;
    double max_stall_s;
    uint64_t total_bytes_fetched;
    uint64_t total_bytes_served;
    uint64_t hits;
    uint64_t misses;
    uint64_t hedged_count;
    uint64_t hedged_wins;
};

static PrefetchSlot* pf_find_slot_locked(PrefetchState* pf, uint64_t blk) {
    for (int i = 0; i < pf->n_slots; ++i) {
        if (pf->slots[i].state != SLOT_EMPTY && pf->slots[i].blk == blk) {
            return &pf->slots[i];
        }
    }
    return NULL;
}

static bool pf_demand_push_locked(PrefetchState* pf, uint64_t blk) {
    for (int i = 0; i < pf->demand_len; ++i) {
        int idx = (pf->demand_head + i) % pf->demand_cap;
        if (pf->demand_q[idx] == blk) return true;
    }
    if (pf->demand_len == pf->demand_cap) {
        int ncap = pf->demand_cap * 2;
        uint64_t* nq = (uint64_t*) malloc((size_t) ncap * sizeof(uint64_t));
        if (!nq) return false;
        for (int i = 0; i < pf->demand_len; ++i) {
            nq[i] = pf->demand_q[(pf->demand_head + i) % pf->demand_cap];
        }
        free(pf->demand_q);
        pf->demand_q = nq;
        pf->demand_cap = ncap;
        pf->demand_head = 0;
    }
    int tail = (pf->demand_head + pf->demand_len) % pf->demand_cap;
    pf->demand_q[tail] = blk;
    pf->demand_len++;
    return true;
}

static uint64_t pf_demand_peek_locked(const PrefetchState* pf) {
    return pf->demand_q[pf->demand_head];
}

static void pf_demand_pop_locked(PrefetchState* pf) {
    pf->demand_head = (pf->demand_head + 1) % pf->demand_cap;
    pf->demand_len--;
}

static PrefetchSlot* pf_pick_evict_slot_locked(PrefetchState* pf, bool is_demand, uint64_t target_blk) {
    // Priority 1: EMPTY or FAILED slot (prefer one that already has an mmap'd buffer to avoid page faults).
    PrefetchSlot* p1_mapped = NULL;
    PrefetchSlot* p1_unmapped = NULL;
    for (int i = 0; i < pf->n_slots; ++i) {
        PrefetchSlot* s = &pf->slots[i];
        if (!s->primary_busy && s->readers == 0 && (s->state == SLOT_EMPTY || s->state == SLOT_FAILED)) {
            if (s->buf) {
                p1_mapped = s;
                break;
            }
            if (!p1_unmapped) p1_unmapped = s;
        }
    }
    if (p1_mapped) return p1_mapped;
    if (p1_unmapped) return p1_unmapped;

    // Priority 2: READY && !primary_busy && readers == 0 && fully consumed (pick lowest blk / oldest use).
    PrefetchSlot* p2 = NULL;
    for (int i = 0; i < pf->n_slots; ++i) {
        PrefetchSlot* s = &pf->slots[i];
        if (!s->primary_busy && s->state == SLOT_READY && s->readers == 0 && s->consumed >= s->len) {
            if (!p2 || s->blk < p2->blk || (s->blk == p2->blk && s->last_use < p2->last_use)) {
                p2 = s;
            }
        }
    }
    if (p2) return p2;

    // Priority 3: READY && !primary_busy && readers == 0 && behind active reader frontier.
    PrefetchSlot* p3 = NULL;
    for (int i = 0; i < pf->n_slots; ++i) {
        PrefetchSlot* s = &pf->slots[i];
        if (!s->primary_busy && s->state == SLOT_READY && s->readers == 0 && pf->has_reader && s->blk + 4 < pf->max_reader_blk) {
            if (!p3 || s->blk < p3->blk) p3 = s;
        }
    }
    if (p3) return p3;

    // Priority 4 (demand misses only): evict READY && !primary_busy && readers == 0 furthest from target_blk.
    if (!is_demand) return NULL;
    PrefetchSlot* p4 = NULL;
    uint64_t best_dist = 0;
    for (int i = 0; i < pf->n_slots; ++i) {
        PrefetchSlot* s = &pf->slots[i];
        if (!s->primary_busy && s->state == SLOT_READY && s->readers == 0) {
            uint64_t dist = (s->blk > target_blk) ? (s->blk - target_blk) : (target_blk - s->blk);
            if (!p4 || dist > best_dist || (dist == best_dist && s->last_use < p4->last_use)) {
                p4 = s;
                best_dist = dist;
            }
        }
    }
    return p4;
}

static void pf_reap_idle_locked(PrefetchState* pf, double now_s, bool force) {
    if (atomic_load_explicit(&pf->workers_paused, memory_order_relaxed) || !pf->has_reader) return;
    if (pf->loading_cnt > 0 || pf->active_hedges > 0 || pf->active_readers > 0 || pf->demand_len > 0) return;
    double idle_s = now_s - pf->last_read_mono;
    bool pass_complete = (pf->last_blk_touched && pf->total_bytes_served >= (pf->reg->len * 3ull) / 4ull)
                         || (pf->total_bytes_served >= (pf->reg->len * 85ull) / 100ull);
    double threshold = (pf->last_blk_touched || pass_complete) ? 1.0 : 3.0;
    if (!force && idle_s < threshold) return;

    int freed = 0;
    for (int i = 0; i < pf->n_slots; ++i) {
        PrefetchSlot* s = &pf->slots[i];
        if (s->buf) {
            munmap(s->buf, pf->chunk_bytes);
            s->buf = NULL;
            freed++;
        }
        if (s->hedge_win_buf) {
            munmap(s->hedge_win_buf, pf->chunk_bytes);
            s->hedge_win_buf = NULL;
            freed++;
        }
        s->hedged = false;
        s->primary_busy = false;
        s->state = SLOT_EMPTY;
        s->consumed = 0;
        s->len = 0;
    }
    atomic_store_explicit(&pf->workers_paused, true, memory_order_release);
    if (pass_complete) {
        atomic_store_explicit(&pf->initial_pass_done, true, memory_order_release);
    }
    double dt = pf->last_read_mono - pf->first_read_mono;
    if (dt < 1e-3) dt = 1e-3;
    fprintf(
        stderr,
        "[basalt_vfile] prefetch released: %.2f GiB fetched, %.2f GiB served in %.1fs "
        "(%.0f MB/s, hits=%" PRIu64 ", misses=%" PRIu64 ", hedged=%" PRIu64 "/%" PRIu64
        ", max_stall=%.0fms, freed=%d slots, complete=%d)\n",
        (double) pf->total_bytes_fetched / 1073741824.0,
        (double) pf->total_bytes_served / 1073741824.0,
        dt,
        (double) pf->total_bytes_fetched / 1e6 / dt,
        pf->hits,
        pf->misses,
        pf->hedged_wins,
        pf->hedged_count,
        pf->max_stall_s * 1000.0,
        freed,
        (int) pass_complete
    );
    pthread_cond_broadcast(&pf->cv_workers);
}

static void pf_reap_other_regions(Region* cur_reg) {
    double now_s = vfile_now_mono();
    for (int i = 0; i < g_n_regions; ++i) {
        Region* r = &g_regions[i];
        if (r == cur_reg || r->kind != REG_HTTP) continue;
        pthread_mutex_lock(&r->pf_mu);
        PrefetchState* other = r->pf;
        pthread_mutex_unlock(&r->pf_mu);
        if (!other || other->owner_pid != getpid()) continue;
        pthread_mutex_lock(&other->mu);
        pf_reap_idle_locked(other, now_s, true);
        pthread_mutex_unlock(&other->mu);
    }
}

static void* prefetch_worker_main(void* arg) {
    PrefetchState* pf = (PrefetchState*) arg;
    CURL* c = NULL;

    pthread_mutex_lock(&pf->mu);
    for (;;) {
        if (atomic_load_explicit(&pf->workers_paused, memory_order_relaxed)) {
            if (c) {
                pthread_mutex_unlock(&pf->mu);
                g_curl.easy_cleanup(c);
                c = NULL;
                pthread_mutex_lock(&pf->mu);
                continue;
            }
            pthread_cond_wait(&pf->cv_workers, &pf->mu);
            continue;
        }

        PrefetchSlot* slot = NULL;
        uint64_t blk = 0;
        bool have_work = false;

        // 1. Drain demand-miss queue first (strict priority over speculative prefetch).
        while (pf->demand_len > 0) {
            uint64_t cand = pf_demand_peek_locked(pf);
            PrefetchSlot* existing = pf_find_slot_locked(pf, cand);
            if (existing) {
                if (existing->state == SLOT_LOADING || existing->state == SLOT_READY) {
                    pf_demand_pop_locked(pf);
                    continue;
                }
                if (existing->state == SLOT_FAILED && existing->readers == 0) {
                    pf_demand_pop_locked(pf);
                    slot = existing;
                    blk = cand;
                    have_work = true;
                    break;
                }
            }
            slot = pf_pick_evict_slot_locked(pf, true, cand);
            if (slot) {
                pf_demand_pop_locked(pf);
                blk = cand;
                have_work = true;
            }
            break;
        }

        // 2. Otherwise schedule speculative sequential prefetch within bounded lookahead.
        if (!have_work && pf->has_reader) {
            uint64_t lookahead = (pf->n_slots > 8) ? (uint64_t) (pf->n_slots - 8) : 4ull;
            while (pf->next_spec_blk < pf->total_blks &&
                   pf->next_spec_blk <= pf->max_reader_blk + lookahead) {
                if (pf_find_slot_locked(pf, pf->next_spec_blk) != NULL) {
                    pf->next_spec_blk++;
                    continue;
                }
                slot = pf_pick_evict_slot_locked(pf, false, pf->next_spec_blk);
                if (slot) {
                    blk = pf->next_spec_blk++;
                    have_work = true;
                }
                break;
            }
        }

        if (!have_work) {
            pf_reap_idle_locked(pf, vfile_now_mono(), false);
            if (atomic_load_explicit(&pf->workers_paused, memory_order_relaxed)) continue;
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_sec += 1;
            pthread_cond_timedwait(&pf->cv_workers, &pf->mu, &ts);
            continue;
        }

        uint64_t blk_rel_off = blk * (uint64_t) pf->chunk_bytes;
        uint64_t rem = pf->reg->len - blk_rel_off;
        size_t blk_len = (rem < (uint64_t) pf->chunk_bytes) ? (size_t) rem : pf->chunk_bytes;
        uint8_t* buf = slot->buf;
        uint8_t* stale_win = slot->hedge_win_buf;
        uint64_t my_gen = ++pf->slot_gen;
        slot->blk = blk;
        slot->gen = my_gen;
        slot->len = blk_len;
        slot->consumed = 0;
        slot->hedged = false;
        slot->hedge_win_buf = NULL;
        slot->primary_busy = true;
        slot->state = SLOT_LOADING;
        pf->loading_cnt++;
        pthread_mutex_unlock(&pf->mu);

        if (stale_win) {
            munmap(stale_win, pf->chunk_bytes);
        }
        bool ok = true;
        if (!buf) {
            void* p = real_mmap(NULL, pf->chunk_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) {
                ok = false;
            } else {
                buf = (uint8_t*) p;
            }
        }
        if (ok) {
            ok = http_fetch_with_handle(&c, pf->reg, pf->reg->off + blk_rel_off, buf, blk_len);
        }

        pthread_mutex_lock(&pf->mu);
        slot->buf = buf;
        slot->primary_busy = false;
        pf->loading_cnt--;
        if (slot->state == SLOT_LOADING && slot->gen == my_gen) {
            slot->last_use = ++pf->use_seq;
            if (ok) {
                slot->state = SLOT_READY;
                pf->total_bytes_fetched += blk_len;
            } else {
                slot->state = SLOT_FAILED;
            }
            pthread_cond_broadcast(&pf->cv_readers);
        }
        if (pf->loading_cnt == 0 && pf->active_hedges == 0) {
            pthread_cond_broadcast(&pf->cv_workers);
        }
    }
    return NULL;
}

static PrefetchState* prefetch_ensure_started(Region* reg, size_t req_len) {
    if (!g_prefetch_env || g_prefetch_workers <= 0 || reg->len < g_prefetch_min_bytes) {
        return NULL;
    }
    // Check fast path under reg->pf_mu; reap other regions only outside reg->pf_mu to avoid lock inversion.
    pthread_mutex_lock(&reg->pf_mu);
    PrefetchState* pf = reg->pf;
    if (pf) {
        pid_t cur_pid = getpid();
        bool done = atomic_load_explicit(&pf->initial_pass_done, memory_order_acquire);
        bool paused = atomic_load_explicit(&pf->workers_paused, memory_order_acquire);
        pthread_mutex_unlock(&reg->pf_mu);
        if (pf->owner_pid != cur_pid || done) return NULL;
        if (paused) {
            if (req_len < (256u << 10)) return NULL;
            pf_reap_other_regions(reg);
        }
        return pf;
    }
    // Do not spin up 64-96 speculative workers for tiny metadata/fingerprint probes (< 256 KiB).
    if (req_len < (256u << 10)) {
        pthread_mutex_unlock(&reg->pf_mu);
        return NULL;
    }
    pthread_mutex_unlock(&reg->pf_mu);

    // Free any previously finished or preempted HTTP region's mmap ring before allocating this region's ring.
    pf_reap_other_regions(reg);

    pthread_mutex_lock(&reg->pf_mu);
    pf = reg->pf;
    if (pf) {
        pid_t cur_pid = getpid();
        bool done = atomic_load_explicit(&pf->initial_pass_done, memory_order_acquire);
        bool paused = atomic_load_explicit(&pf->workers_paused, memory_order_acquire);
        pthread_mutex_unlock(&reg->pf_mu);
        if (pf->owner_pid != cur_pid || done) return NULL;
        if (paused && req_len < (256u << 10)) return NULL;
        return pf;
    }

    pthread_once(&g_curl.once, init_curl_once);
    if (!g_curl.ok || !resolve_http_region(reg, 0)) {
        pthread_mutex_unlock(&reg->pf_mu);
        return NULL;
    }

    pf = (PrefetchState*) calloc(1, sizeof(PrefetchState));
    if (!pf) {
        pthread_mutex_unlock(&reg->pf_mu);
        return NULL;
    }
    pf->reg = reg;
    pf->owner_pid = getpid();
    pf->chunk_bytes = (size_t) g_prefetch_chunk_mb << 20;
    pf->total_blks = (reg->len + (uint64_t) pf->chunk_bytes - 1ull) / (uint64_t) pf->chunk_bytes;
    pf->n_slots = g_prefetch_slots;
    if (pf->total_blks < (uint64_t) pf->n_slots && pf->total_blks >= 4) {
        pf->n_slots = (int) pf->total_blks;
    }
    // Keep at least 4 slots free of concurrent LOADING workers (when n_slots >= 8) so demand misses never starve.
    int max_w = (pf->n_slots >= 8) ? (pf->n_slots - 4) : (pf->n_slots > 1 ? pf->n_slots - 1 : 1);
    pf->n_workers = g_prefetch_workers;
    if (pf->n_workers > max_w) pf->n_workers = max_w;
    if ((uint64_t) pf->n_workers > pf->total_blks) pf->n_workers = (int) (pf->total_blks ? pf->total_blks : 1);

    pf->slots = (PrefetchSlot*) calloc((size_t) pf->n_slots, sizeof(PrefetchSlot));
    pf->demand_cap = pf->n_slots * 4;
    if (pf->demand_cap < 256) pf->demand_cap = 256;
    pf->demand_q = (uint64_t*) calloc((size_t) pf->demand_cap, sizeof(uint64_t));
    if (!pf->slots || !pf->demand_q) {
        free(pf->slots);
        free(pf->demand_q);
        free(pf);
        pthread_mutex_unlock(&reg->pf_mu);
        return NULL;
    }
    pthread_mutex_init(&pf->mu, NULL);
    pthread_cond_init(&pf->cv_workers, NULL);
    pthread_cond_init(&pf->cv_readers, NULL);

    int spawned = 0;
    for (int i = 0; i < pf->n_workers; ++i) {
        pthread_t tid;
        if (pthread_create(&tid, NULL, prefetch_worker_main, pf) == 0) {
            pthread_detach(tid);
            spawned++;
        }
    }
    if (spawned == 0) {
        free(pf->slots);
        free(pf->demand_q);
        free(pf);
        pthread_mutex_unlock(&reg->pf_mu);
        return NULL;
    }
    pf->n_workers = spawned;
    reg->pf = pf;
    fprintf(
        stderr,
        "[basalt_vfile] prefetch started: region=%.2f GiB workers=%d chunk=%d MiB slots=%d (max %.2f GiB RAM)\n",
        (double) reg->len / 1073741824.0,
        pf->n_workers,
        g_prefetch_chunk_mb,
        pf->n_slots,
        (double) ((uint64_t) pf->n_slots * (uint64_t) pf->chunk_bytes) / 1073741824.0
    );
    pthread_mutex_unlock(&reg->pf_mu);
    return pf;
}

typedef struct {
    PrefetchState* pf;
    PrefetchSlot* slot;
    uint64_t blk;
    uint64_t gen;
    uint64_t blk_rel_off;
    size_t blk_len;
    uint8_t* buf;
} HedgeCtx;

static void* hedge_worker_main(void* arg) {
    HedgeCtx* ctx = (HedgeCtx*) arg;
    PrefetchState* pf = ctx->pf;
    PrefetchSlot* slot = ctx->slot;

    bool ok = http_fetch_single(pf->reg, pf->reg->off + ctx->blk_rel_off, ctx->buf, ctx->blk_len);
    uint8_t* discard = ctx->buf;

    pthread_mutex_lock(&pf->mu);
    if (ok && slot->state == SLOT_LOADING && slot->blk == ctx->blk && slot->gen == ctx->gen) {
        slot->hedge_win_buf = ctx->buf;
        slot->last_use = ++pf->use_seq;
        slot->state = SLOT_READY;
        pf->total_bytes_fetched += ctx->blk_len;
        pf->hedged_wins++;
        discard = NULL;
        pthread_cond_broadcast(&pf->cv_readers);
    }
    pf->active_hedges--;
    if (pf->loading_cnt == 0 && pf->active_hedges == 0) {
        pthread_cond_broadcast(&pf->cv_workers);
    }
    pthread_mutex_unlock(&pf->mu);

    if (discard) {
        munmap(discard, pf->chunk_bytes);
    }
    free(ctx);
    return NULL;
}

static bool pf_maybe_launch_hedge_locked(PrefetchState* pf, PrefetchSlot* slot, uint64_t blk, uint64_t blk_rel_off, size_t blk_len) {
    if (g_hedge_after_s <= 0.0 || slot->hedged || slot->gen == 0 || pf->active_hedges >= 4) {
        return false;
    }
    void* p = real_mmap(NULL, pf->chunk_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return false;
    }
    HedgeCtx* ctx = (HedgeCtx*) malloc(sizeof(HedgeCtx));
    if (!ctx) {
        munmap(p, pf->chunk_bytes);
        return false;
    }
    ctx->pf = pf;
    ctx->slot = slot;
    ctx->blk = blk;
    ctx->gen = slot->gen;
    ctx->blk_rel_off = blk_rel_off;
    ctx->blk_len = blk_len;
    ctx->buf = (uint8_t*) p;

    slot->hedged = true;
    pf->active_hedges++;
    pf->hedged_count++;
    pthread_t tid;
    if (pthread_create(&tid, NULL, hedge_worker_main, ctx) != 0) {
        slot->hedged = false;
        pf->active_hedges--;
        pf->hedged_count--;
        munmap(p, pf->chunk_bytes);
        free(ctx);
        return false;
    }
    pthread_detach(tid);
    return true;
}

static bool prefetch_read_region(PrefetchState* pf, uint64_t abs_off, uint8_t* dst, size_t len) {
    uint64_t cur_rel = abs_off - pf->reg->off;
    size_t rem = len;
    uint8_t* out = dst;

    while (rem > 0) {
        uint64_t blk = cur_rel / (uint64_t) pf->chunk_bytes;
        uint64_t blk_rel_off = blk * (uint64_t) pf->chunk_bytes;
        uint64_t blk_avail = pf->reg->len - blk_rel_off;
        size_t blk_len = (blk_avail < (uint64_t) pf->chunk_bytes) ? (size_t) blk_avail : pf->chunk_bytes;
        size_t in_blk = (size_t) (cur_rel - blk_rel_off);
        size_t copy_n = blk_len - in_blk;
        if (copy_n > rem) copy_n = rem;

        bool waited = false;
        double wait_start = 0.0;
        pthread_mutex_lock(&pf->mu);
        double now_s = vfile_now_mono();
        pf->last_read_mono = now_s;
        bool wake_workers = false;
        if (!pf->has_reader) {
            pf->has_reader = true;
            pf->first_read_mono = now_s;
            pf->last_progress_mono = now_s;
            pf->last_progress_bytes = pf->total_bytes_fetched;
            pf->max_reader_blk = blk;
            pf->next_spec_blk = blk;
            wake_workers = true;
        } else {
            if (blk > pf->max_reader_blk) {
                pf->max_reader_blk = blk;
                wake_workers = true;
            }
            if (blk > pf->next_spec_blk) {
                pf->next_spec_blk = blk;
                wake_workers = true;
            }
        }
        if (atomic_load_explicit(&pf->workers_paused, memory_order_relaxed)) {
            atomic_store_explicit(&pf->workers_paused, false, memory_order_release);
            pf->first_read_mono = now_s;
            pf->last_progress_mono = now_s;
            pf->last_progress_bytes = pf->total_bytes_fetched;
            pf->next_spec_blk = blk;
            pf->max_reader_blk = blk;
            pf->last_blk_touched = false;
            wake_workers = true;
            fprintf(
                stderr,
                "[basalt_vfile] prefetch resumed: region=%.2f GiB blk=%" PRIu64 "\n",
                (double) pf->reg->len / 1073741824.0,
                blk
            );
        }
        if (wake_workers) {
            pthread_cond_broadcast(&pf->cv_workers);
        }

        PrefetchSlot* slot = NULL;
        for (;;) {
            slot = pf_find_slot_locked(pf, blk);
            if (slot && slot->state == SLOT_READY) {
                slot->readers++;
                pf->active_readers++;
                slot->last_use = ++pf->use_seq;
                if (waited) {
                    pf->misses++;
                    double stall_s = vfile_now_mono() - wait_start;
                    if (stall_s > pf->max_stall_s) pf->max_stall_s = stall_s;
                } else {
                    pf->hits++;
                }
                break;
            }
            if (slot && slot->state == SLOT_LOADING) {
                if (!waited) {
                    waited = true;
                    wait_start = vfile_now_mono();
                }
                double waited_s = vfile_now_mono() - wait_start;
                if (g_hedge_after_s > 0.0 && !slot->hedged && waited_s >= g_hedge_after_s) {
                    pf_maybe_launch_hedge_locked(pf, slot, blk, blk_rel_off, blk_len);
                    pthread_cond_wait(&pf->cv_readers, &pf->mu);
                    continue;
                }
                if (g_hedge_after_s > 0.0 && !slot->hedged) {
                    double left_s = g_hedge_after_s - waited_s;
                    if (left_s > 0.5) left_s = 0.5;
                    struct timespec ts;
                    clock_gettime(CLOCK_REALTIME, &ts);
                    long add_ns = (long) (left_s * 1e9);
                    ts.tv_sec += add_ns / 1000000000L;
                    ts.tv_nsec += add_ns % 1000000000L;
                    if (ts.tv_nsec >= 1000000000L) {
                        ts.tv_sec += 1;
                        ts.tv_nsec -= 1000000000L;
                    }
                    pthread_cond_timedwait(&pf->cv_readers, &pf->mu, &ts);
                    continue;
                }
                pthread_cond_wait(&pf->cv_readers, &pf->mu);
                continue;
            }
            if (slot && slot->state == SLOT_FAILED) {
                if (waited) {
                    pthread_mutex_unlock(&pf->mu);
                    errno = EIO;
                    return false;
                }
                if (!slot->primary_busy && slot->readers == 0) {
                    slot->state = SLOT_EMPTY;
                }
            }
            if (!waited) {
                waited = true;
                wait_start = vfile_now_mono();
            }
            if (!pf_demand_push_locked(pf, blk)) {
                pthread_mutex_unlock(&pf->mu);
                errno = ENOMEM;
                return false;
            }
            pthread_cond_broadcast(&pf->cv_workers);
            pthread_cond_wait(&pf->cv_readers, &pf->mu);
        }
        const uint8_t* src = (slot->hedge_win_buf ? slot->hedge_win_buf : slot->buf) + in_blk;
        pthread_mutex_unlock(&pf->mu);

        memcpy(out, src, copy_n);

        pthread_mutex_lock(&pf->mu);
        slot->readers--;
        pf->active_readers--;
        slot->consumed += copy_n;
        if (slot->consumed > slot->len) slot->consumed = slot->len;
        pf->total_bytes_served += copy_n;
        double done_s = vfile_now_mono();
        pf->last_read_mono = done_s;
        if (done_s - pf->last_progress_mono >= 10.0) {
            double dt = done_s - pf->last_progress_mono;
            uint64_t db = pf->total_bytes_fetched - pf->last_progress_bytes;
            fprintf(
                stderr,
                "[basalt_vfile] prefetch progress: %.2f/%.2f GiB (%.0f MB/s, hits=%" PRIu64
                ", misses=%" PRIu64 ", hedged=%" PRIu64 "/%" PRIu64 ", max_stall=%.0fms)\n",
                (double) pf->total_bytes_served / 1073741824.0,
                (double) pf->reg->len / 1073741824.0,
                (double) db / 1e6 / (dt > 1e-3 ? dt : 1e-3),
                pf->hits,
                pf->misses,
                pf->hedged_wins,
                pf->hedged_count,
                pf->max_stall_s * 1000.0
            );
            pf->last_progress_mono = done_s;
            pf->last_progress_bytes = pf->total_bytes_fetched;
        }
        if (blk == pf->total_blks - 1) {
            pf->last_blk_touched = true;
        }
        if (slot->readers == 0 && (slot->consumed >= slot->len || pf->demand_len > 0 || pf->active_readers == 0)) {
            pthread_cond_broadcast(&pf->cv_workers);
        }
        pthread_mutex_unlock(&pf->mu);

        cur_rel += copy_n;
        out += copy_n;
        rem -= copy_n;
    }
    return true;
}

typedef struct {
    Region* reg;
    uint64_t off;
    uint8_t* dst;
    size_t len;
    bool ok;
} SubRangeTask;

static void* subrange_worker(void* arg) {
    SubRangeTask* t = (SubRangeTask*) arg;
    t->ok = http_fetch_single(t->reg, t->off, t->dst, t->len);
    return NULL;
}

static bool http_fetch_region(Region* reg, uint64_t off, uint8_t* dst, size_t len) {
    PrefetchState* pf = prefetch_ensure_started(reg, len);
    if (pf) {
        return prefetch_read_region(pf, off, dst, len);
    }
    if (g_subconns <= 1 || len < (4ull << 20)) {
        return http_fetch_single(reg, off, dst, len);
    }
    int n = g_subconns;
    if (n > 8) n = 8;
    SubRangeTask tasks[8];
    pthread_t tids[8];
    size_t base = len / (size_t) n;
    size_t rem = len % (size_t) n;
    size_t cur = 0;
    for (int i = 0; i < n; ++i) {
        size_t part = base + ((size_t) i < rem ? 1 : 0);
        tasks[i].reg = reg;
        tasks[i].off = off + cur;
        tasks[i].dst = dst + cur;
        tasks[i].len = part;
        tasks[i].ok = false;
        cur += part;
    }
    // Spawn helpers 1..n-1 and run chunk 0 on calling thread.
    for (int i = 1; i < n; ++i) {
        if (pthread_create(&tids[i], NULL, subrange_worker, &tasks[i]) != 0) {
            tasks[i].ok = http_fetch_single(tasks[i].reg, tasks[i].off, tasks[i].dst, tasks[i].len);
            tids[i] = 0;
        }
    }
    tasks[0].ok = http_fetch_single(tasks[0].reg, tasks[0].off, tasks[0].dst, tasks[0].len);
    for (int i = 1; i < n; ++i) {
        if (tids[i]) pthread_join(tids[i], NULL);
    }
    for (int i = 0; i < n; ++i) {
        if (!tasks[i].ok) return false;
    }
    return true;
}

static int ensure_map_fd(Region* reg) {
    int fd = atomic_load_explicit(&reg->map_fd, memory_order_acquire);
    if (fd >= 0) return fd;
    pthread_mutex_lock(&reg->map_mu);
    fd = atomic_load_explicit(&reg->map_fd, memory_order_relaxed);
    if (fd < 0) {
        fd = real_open(reg->target, O_RDONLY | O_CLOEXEC);
        atomic_store_explicit(&reg->map_fd, fd, memory_order_release);
    }
    pthread_mutex_unlock(&reg->map_mu);
    return fd;
}

static bool pread_fd_exact(int fd, uint64_t foff, uint8_t* dst, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = real_pread64 ? real_pread64(fd, dst + done, len - done, (off64_t) (foff + done))
                                 : real_pread(fd, dst + done, len - done, (off_t) (foff + done));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            errno = EIO;
            return false;
        }
        done += (size_t) r;
    }
    return true;
}

static bool map_read_region(Region* reg, uint64_t off, uint8_t* dst, size_t len) {
    int fd = ensure_map_fd(reg);
    if (fd < 0) {
        errno = EIO;
        return false;
    }
    return pread_fd_exact(fd, off - reg->off, dst, len);
}

static int ensure_overlay_fd(OverlayFile* of) {
    int fd = atomic_load_explicit(&of->fd, memory_order_acquire);
    if (fd >= 0) return fd;
    pthread_mutex_lock(&of->mu);
    fd = atomic_load_explicit(&of->fd, memory_order_relaxed);
    if (fd < 0) {
        fd = real_open(of->path, O_RDONLY | O_CLOEXEC);
        atomic_store_explicit(&of->fd, fd, memory_order_release);
    }
    pthread_mutex_unlock(&of->mu);
    return fd;
}

static bool overlay_read_range(const OverlayRange* ov, uint64_t voff, uint8_t* dst, size_t len) {
    int fd = ensure_overlay_fd(&g_ov_files[ov->file_idx]);
    if (fd < 0) {
        errno = EIO;
        return false;
    }
    return pread_fd_exact(fd, ov->foff + (voff - ov->voff), dst, len);
}

static ssize_t vfile_pread_impl(uint64_t off, void* dst, size_t n) {
    if (off >= g_total_size) return 0;
    if (n == 0) return 0;
    if (n > g_total_size - off) n = (size_t) (g_total_size - off);

    uint8_t* out = (uint8_t*) dst;
    size_t done = 0;
    while (done < n) {
        uint64_t cur = off + done;
        size_t take = n - done;

        // Check sorted OVERLAY ranges first (e.g. compact RAM-abliterated target tensors).
        if (g_n_overlays > 0) {
            int lo = 0, hi = g_n_overlays;
            while (lo < hi) {
                int mid = lo + (hi - lo) / 2;
                if (g_overlays[mid].voff + g_overlays[mid].len <= cur) lo = mid + 1;
                else hi = mid;
            }
            if (lo < g_n_overlays) {
                const OverlayRange* ov = &g_overlays[lo];
                if (cur >= ov->voff && cur < ov->voff + ov->len) {
                    uint64_t ov_avail = (ov->voff + ov->len) - cur;
                    if ((uint64_t) take > ov_avail) take = (size_t) ov_avail;
                    if (!overlay_read_range(ov, cur, out + done, take)) return -1;
                    done += take;
                    continue;
                }
                if (ov->voff > cur && ov->voff - cur < (uint64_t) take) {
                    take = (size_t) (ov->voff - cur);
                }
            }
        }

        Region* hit = NULL;
        for (int i = 0; i < g_n_regions; ++i) {
            Region* r = &g_regions[i];
            if (cur >= r->off && cur < r->off + r->len) {
                hit = r;
                break;
            }
        }
        if (!hit) {
            fprintf(stderr, "[basalt_vfile] ERROR: unmapped virtual offset %" PRIu64 "\n", cur);
            errno = EIO;
            return -1;
        }
        uint64_t reg_avail = (hit->off + hit->len) - cur;
        if ((uint64_t) take > reg_avail) take = (size_t) reg_avail;

        bool ok = (hit->kind == REG_MAP) ? map_read_region(hit, cur, out + done, take)
                                         : http_fetch_region(hit, cur, out + done, take);
        if (!ok) return -1;
        done += take;
    }
    return (ssize_t) done;
}

// ---- Path & fd matching helpers ----
static bool is_vpath_match(const char* path) {
    if (!g_enabled || !path || !path[0]) return false;
    if (strcmp(path, g_vpath) == 0) return true;
    // Also match normalized duplicate slashes if any.
    return false;
}

static bool is_vfd(int fd) {
    if (!g_enabled || fd < 0 || fd >= MAX_VFDS) return false;
    pthread_mutex_lock(&g_vfd_mu);
    bool a = g_vfds[fd].active;
    pthread_mutex_unlock(&g_vfd_mu);
    return a;
}

static bool is_proc_self_vfd(const char* path) {
    if (!g_enabled || !path) return false;
    if (strncmp(path, "/proc/self/fd/", 14) != 0) return false;
    char* end = NULL;
    long v = strtol(path + 14, &end, 10);
    if (!end || *end != '\0' || v < 0 || v >= MAX_VFDS) return false;
    return is_vfd((int) v);
}

static bool is_at_vpath(int dirfd, const char* path) {
    if (!g_enabled || !path || !path[0]) return false;
    if (dirfd != AT_FDCWD && path[0] != '/') return false;
    return is_vpath_match(path) || is_proc_self_vfd(path);
}

static bool is_at_vpath_only(int dirfd, const char* path) {
    if (!g_enabled || !path || !path[0]) return false;
    if (dirfd != AT_FDCWD && path[0] != '/') return false;
    return is_vpath_match(path);
}

static bool is_at_empty_vfd(int dirfd, const char* path, int flags) {
    if (!(flags & AT_EMPTY_PATH)) return false;
    if (path && path[0] != '\0') return false;
    return is_vfd(dirfd);
}

static int open_virtual_fd(int flags) {
    if (flags & O_DIRECT) {
        // Signal Basalt Loader/ModelFile to use buffered pread path cleanly.
        errno = EINVAL;
        return -1;
    }
    int base_flags = O_RDONLY;
    if (flags & O_CLOEXEC) base_flags |= O_CLOEXEC;
    int fd = real_open("/dev/null", base_flags);
    if (fd < 0) return -1;
    if (fd >= MAX_VFDS) {
        real_close(fd);
        errno = EMFILE;
        return -1;
    }
    pthread_mutex_lock(&g_vfd_mu);
    g_vfds[fd].active = true;
    g_vfds[fd].pos = 0;
    pthread_mutex_unlock(&g_vfd_mu);
    return fd;
}

static void fill_vstat(struct stat* st) {
    memset(st, 0, sizeof(*st));
    st->st_dev = 1;
    st->st_ino = 1;
    st->st_mode = S_IFREG | 0444;
    st->st_nlink = 1;
    st->st_size = (off_t) g_total_size;
    st->st_blksize = 4096;
    st->st_blocks = (blkcnt_t) ((g_total_size + 511ull) / 512ull);
}

static void fill_vstat64(struct stat64* st) {
    memset(st, 0, sizeof(*st));
    st->st_dev = 1;
    st->st_ino = 1;
    st->st_mode = S_IFREG | 0444;
    st->st_nlink = 1;
    st->st_size = (off64_t) g_total_size;
    st->st_blksize = 4096;
    st->st_blocks = (blkcnt64_t) ((g_total_size + 511ull) / 512ull);
}

// ---- Intercepted POSIX & glibc functions ----
int open(const char* pathname, int flags, ...) {
    ensure_init();
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t) va_arg(ap, int);
        va_end(ap);
    }
    if (is_vpath_match(pathname) || is_proc_self_vfd(pathname)) {
        return open_virtual_fd(flags);
    }
    return real_open(pathname, flags, mode);
}

int open64(const char* pathname, int flags, ...) {
    ensure_init();
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t) va_arg(ap, int);
        va_end(ap);
    }
    if (is_vpath_match(pathname) || is_proc_self_vfd(pathname)) {
        return open_virtual_fd(flags);
    }
    if (real_open64) return real_open64(pathname, flags, mode);
    return real_open(pathname, flags, mode);
}

int openat(int dirfd, const char* pathname, int flags, ...) {
    ensure_init();
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t) va_arg(ap, int);
        va_end(ap);
    }
    if (is_at_vpath(dirfd, pathname)) {
        return open_virtual_fd(flags);
    }
    return real_openat(dirfd, pathname, flags, mode);
}

int openat64(int dirfd, const char* pathname, int flags, ...) {
    ensure_init();
    mode_t mode = 0;
    if (flags & (O_CREAT | O_TMPFILE)) {
        va_list ap;
        va_start(ap, flags);
        mode = (mode_t) va_arg(ap, int);
        va_end(ap);
    }
    if (is_at_vpath(dirfd, pathname)) {
        return open_virtual_fd(flags);
    }
    if (real_openat64) return real_openat64(dirfd, pathname, flags, mode);
    return real_openat(dirfd, pathname, flags, mode);
}

int close(int fd) {
    ensure_init();
    if (g_enabled && fd >= 0 && fd < MAX_VFDS) {
        pthread_mutex_lock(&g_vfd_mu);
        g_vfds[fd].active = false;
        g_vfds[fd].pos = 0;
        pthread_mutex_unlock(&g_vfd_mu);
    }
    return real_close(fd);
}

ssize_t pread(int fd, void* buf, size_t count, off_t offset) {
    ensure_init();
    if (is_vfd(fd)) {
        if (offset < 0) { errno = EINVAL; return -1; }
        return vfile_pread_impl((uint64_t) offset, buf, count);
    }
    return real_pread(fd, buf, count, offset);
}

ssize_t pread64(int fd, void* buf, size_t count, off64_t offset) {
    ensure_init();
    if (is_vfd(fd)) {
        if (offset < 0) { errno = EINVAL; return -1; }
        return vfile_pread_impl((uint64_t) offset, buf, count);
    }
    if (real_pread64) return real_pread64(fd, buf, count, offset);
    return real_pread(fd, buf, count, (off_t) offset);
}

ssize_t read(int fd, void* buf, size_t count) {
    ensure_init();
    if (is_vfd(fd)) {
        pthread_mutex_lock(&g_vfd_mu);
        uint64_t pos = g_vfds[fd].pos;
        pthread_mutex_unlock(&g_vfd_mu);
        ssize_t r = vfile_pread_impl(pos, buf, count);
        if (r > 0) {
            pthread_mutex_lock(&g_vfd_mu);
            if (g_vfds[fd].active) g_vfds[fd].pos = pos + (uint64_t) r;
            pthread_mutex_unlock(&g_vfd_mu);
        }
        return r;
    }
    return real_read(fd, buf, count);
}

static off64_t vfile_lseek_impl(int fd, off64_t offset, int whence) {
    pthread_mutex_lock(&g_vfd_mu);
    int64_t base = 0;
    if (whence == SEEK_SET) base = 0;
    else if (whence == SEEK_CUR) base = (int64_t) g_vfds[fd].pos;
    else if (whence == SEEK_END) base = (int64_t) g_total_size;
    else {
        pthread_mutex_unlock(&g_vfd_mu);
        errno = EINVAL;
        return -1;
    }
    int64_t next = base + (int64_t) offset;
    if (next < 0) {
        pthread_mutex_unlock(&g_vfd_mu);
        errno = EINVAL;
        return -1;
    }
    g_vfds[fd].pos = (uint64_t) next;
    pthread_mutex_unlock(&g_vfd_mu);
    return (off64_t) next;
}

off_t lseek(int fd, off_t offset, int whence) {
    ensure_init();
    if (is_vfd(fd)) return (off_t) vfile_lseek_impl(fd, (off64_t) offset, whence);
    return real_lseek(fd, offset, whence);
}

off64_t lseek64(int fd, off64_t offset, int whence) {
    ensure_init();
    if (is_vfd(fd)) return vfile_lseek_impl(fd, offset, whence);
    if (real_lseek64) return real_lseek64(fd, offset, whence);
    return (off64_t) real_lseek(fd, (off_t) offset, whence);
}

static void mirror_vfd(int oldfd, int newfd) {
    if (!g_enabled || newfd < 0 || newfd >= MAX_VFDS) return;
    pthread_mutex_lock(&g_vfd_mu);
    if (oldfd >= 0 && oldfd < MAX_VFDS && g_vfds[oldfd].active) {
        g_vfds[newfd] = g_vfds[oldfd];
    } else {
        g_vfds[newfd].active = false;
        g_vfds[newfd].pos = 0;
    }
    pthread_mutex_unlock(&g_vfd_mu);
}

int dup(int oldfd) {
    ensure_init();
    int r = real_dup(oldfd);
    if (r >= 0) mirror_vfd(oldfd, r);
    return r;
}

int dup2(int oldfd, int newfd) {
    ensure_init();
    int r = real_dup2(oldfd, newfd);
    if (r >= 0) mirror_vfd(oldfd, r);
    return r;
}

int dup3(int oldfd, int newfd, int flags) {
    ensure_init();
    int r = real_dup3(oldfd, newfd, flags);
    if (r >= 0) mirror_vfd(oldfd, r);
    return r;
}

static bool fcntl_no_arg(int cmd) {
    switch (cmd) {
        case F_GETFD:
        case F_GETFL:
        case F_GETOWN:
#ifdef F_GETSIG
        case F_GETSIG:
#endif
#ifdef F_GETLEASE
        case F_GETLEASE:
#endif
#ifdef F_GETPIPE_SZ
        case F_GETPIPE_SZ:
#endif
#ifdef F_GET_SEALS
        case F_GET_SEALS:
#endif
            return true;
        default:
            return false;
    }
}

int fcntl(int fd, int cmd, ...) {
    ensure_init();
    int r;
    if (fcntl_no_arg(cmd)) {
        r = real_fcntl(fd, cmd);
    } else {
        va_list ap;
        va_start(ap, cmd);
        void* arg = va_arg(ap, void*);
        va_end(ap);
        r = real_fcntl(fd, cmd, arg);
    }
    if (r >= 0 && (cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC)) {
        mirror_vfd(fd, r);
    }
    return r;
}

#define DEFINE_PATH_STAT(fn, st_type, fill_fn, real_fn, fallback_fn) \
    int fn(const char* pathname, st_type* statbuf) { \
        ensure_init(); \
        if (is_vpath_match(pathname)) { fill_fn(statbuf); return 0; } \
        if (real_fn) return real_fn(pathname, statbuf); \
        return fallback_fn(pathname, (struct stat*) statbuf); \
    }

#define DEFINE_FD_STAT(fn, st_type, fill_fn, real_fn, fallback_fn) \
    int fn(int fd, st_type* statbuf) { \
        ensure_init(); \
        if (is_vfd(fd)) { fill_fn(statbuf); return 0; } \
        if (real_fn) return real_fn(fd, statbuf); \
        return fallback_fn(fd, (struct stat*) statbuf); \
    }

#define DEFINE_XSTAT(fn, st_type, fill_fn, real_fn) \
    int fn(int ver, const char* pathname, st_type* statbuf) { \
        ensure_init(); \
        if (is_vpath_match(pathname)) { fill_fn(statbuf); return 0; } \
        if (real_fn) return real_fn(ver, pathname, statbuf); \
        errno = ENOSYS; \
        return -1; \
    }

DEFINE_PATH_STAT(stat, struct stat, fill_vstat, real_stat, real_stat)
DEFINE_PATH_STAT(stat64, struct stat64, fill_vstat64, real_stat64, real_stat)
DEFINE_PATH_STAT(lstat, struct stat, fill_vstat, real_lstat, real_lstat)
DEFINE_PATH_STAT(lstat64, struct stat64, fill_vstat64, real_lstat64, real_lstat)
DEFINE_FD_STAT(fstat, struct stat, fill_vstat, real_fstat, real_fstat)
DEFINE_FD_STAT(fstat64, struct stat64, fill_vstat64, real_fstat64, real_fstat)
DEFINE_XSTAT(__xstat, struct stat, fill_vstat, real_xstat)
DEFINE_XSTAT(__xstat64, struct stat64, fill_vstat64, real_xstat64)
DEFINE_XSTAT(__lxstat, struct stat, fill_vstat, real_lxstat)
DEFINE_XSTAT(__lxstat64, struct stat64, fill_vstat64, real_lxstat64)

int __fxstat(int ver, int fd, struct stat* statbuf) {
    ensure_init();
    if (is_vfd(fd)) { fill_vstat(statbuf); return 0; }
    if (real_fxstat) return real_fxstat(ver, fd, statbuf);
    errno = ENOSYS;
    return -1;
}

int __fxstat64(int ver, int fd, struct stat64* statbuf) {
    ensure_init();
    if (is_vfd(fd)) { fill_vstat64(statbuf); return 0; }
    if (real_fxstat64) return real_fxstat64(ver, fd, statbuf);
    errno = ENOSYS;
    return -1;
}

int fstatat(int dirfd, const char* pathname, struct stat* statbuf, int flags) {
    ensure_init();
    if (is_at_vpath_only(dirfd, pathname) || is_at_empty_vfd(dirfd, pathname, flags)) {
        fill_vstat(statbuf);
        return 0;
    }
    return real_fstatat(dirfd, pathname, statbuf, flags);
}

int fstatat64(int dirfd, const char* pathname, struct stat64* statbuf, int flags) {
    ensure_init();
    if (is_at_vpath_only(dirfd, pathname) || is_at_empty_vfd(dirfd, pathname, flags)) {
        fill_vstat64(statbuf);
        return 0;
    }
    if (real_fstatat64) return real_fstatat64(dirfd, pathname, statbuf, flags);
    return real_fstatat(dirfd, pathname, (struct stat*) statbuf, flags);
}

int newfstatat(int dirfd, const char* pathname, struct stat* statbuf, int flags) {
    ensure_init();
    if (is_at_vpath_only(dirfd, pathname) || is_at_empty_vfd(dirfd, pathname, flags)) {
        fill_vstat(statbuf);
        return 0;
    }
    if (real_newfstatat) return real_newfstatat(dirfd, pathname, statbuf, flags);
    return real_fstatat(dirfd, pathname, statbuf, flags);
}

int statx(int dirfd, const char* pathname, int flags, unsigned int mask, struct statx* statxbuf) {
    ensure_init();
    if (is_at_vpath_only(dirfd, pathname) || is_at_empty_vfd(dirfd, pathname, flags)) {
        memset(statxbuf, 0, sizeof(*statxbuf));
        statxbuf->stx_mask = STATX_TYPE | STATX_MODE | STATX_NLINK | STATX_SIZE | STATX_BLOCKS | STATX_INO;
        statxbuf->stx_blksize = 4096;
        statxbuf->stx_nlink = 1;
        statxbuf->stx_ino = 1;
        statxbuf->stx_mode = S_IFREG | 0444;
        statxbuf->stx_size = g_total_size;
        statxbuf->stx_blocks = (g_total_size + 511ull) / 512ull;
        return 0;
    }
    if (real_statx) return real_statx(dirfd, pathname, flags, mask, statxbuf);
    errno = ENOSYS;
    return -1;
}

int posix_fadvise(int fd, off_t offset, off_t len, int advice) {
    ensure_init();
    if (is_vfd(fd)) return 0;
    return real_posix_fadvise(fd, offset, len, advice);
}

int posix_fadvise64(int fd, off64_t offset, off64_t len, int advice) {
    ensure_init();
    if (is_vfd(fd)) return 0;
    if (real_posix_fadvise64) return real_posix_fadvise64(fd, offset, len, advice);
    return real_posix_fadvise(fd, (off_t) offset, (off_t) len, advice);
}

static void* vfile_mmap_impl(void* addr, size_t length, int prot, int flags, int fd, uint64_t off) {
    (void) fd;
    vlog("mmap len=%zu off=%" PRIu64 " prot=%d flags=%d", length, off, prot, flags);
    // Fast path: requested range lies wholly inside a single MAP region.
    for (int i = 0; i < g_n_regions; ++i) {
        Region* r = &g_regions[i];
        if (r->kind == REG_MAP && off >= r->off && length <= r->len && (off - r->off) <= r->len - length) {
            int mfd = ensure_map_fd(r);
            if (mfd >= 0) {
                return real_mmap64 ? real_mmap64(addr, length, prot, flags, mfd, (off64_t)(off - r->off))
                                   : real_mmap(addr, length, prot, flags, mfd, (off_t)(off - r->off));
            }
        }
    }
    // Whole-file / multi-region mapping (e.g. GgufFile::open maps [0, total_size) and only reads header + gguf):
    // Reserve VA space with PROT_NONE (0 RAM) and MAP_FIXED-overlay every local MAP region into its exact offset.
    if (addr == NULL && (off % 4096ull) == 0 && length > 0) {
        void* base = real_mmap(NULL, length, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (base == MAP_FAILED) return MAP_FAILED;
        for (int i = 0; i < g_n_regions; ++i) {
            Region* r = &g_regions[i];
            if (r->kind != REG_MAP) continue;
            uint64_t lo = r->off > off ? r->off : off;
            uint64_t hi = (r->off + r->len) < (off + length) ? (r->off + r->len) : (off + length);
            if (hi <= lo) continue;
            uint64_t rel_va = lo - off;
            uint64_t rel_file = lo - r->off;
            if ((rel_va % 4096ull) != 0 || (rel_file % 4096ull) != 0) {
                fprintf(stderr, "[basalt_vfile] ERROR: unaligned MAP overlay rel_va=%" PRIu64 " rel_file=%" PRIu64 "\n",
                        rel_va, rel_file);
                munmap(base, length);
                errno = EINVAL;
                return MAP_FAILED;
            }
            int mfd = ensure_map_fd(r);
            if (mfd < 0) {
                munmap(base, length);
                errno = EIO;
                return MAP_FAILED;
            }
            int mflags = (flags & (MAP_SHARED | MAP_PRIVATE)) | MAP_FIXED;
            void* dst = (uint8_t*) base + rel_va;
            void* mapped = real_mmap64 ? real_mmap64(dst, (size_t)(hi - lo), prot, mflags, mfd, (off64_t)rel_file)
                                       : real_mmap(dst, (size_t)(hi - lo), prot, mflags, mfd, (off_t)rel_file);
            if (mapped == MAP_FAILED) {
                munmap(base, length);
                return MAP_FAILED;
            }
        }
        return base;
    }
    errno = ENODEV;
    return MAP_FAILED;
}

void* mmap(void* addr, size_t length, int prot, int flags, int fd, off_t offset) {
    ensure_init();
    if (is_vfd(fd)) return vfile_mmap_impl(addr, length, prot, flags, fd, (uint64_t)offset);
    return real_mmap(addr, length, prot, flags, fd, offset);
}

void* mmap64(void* addr, size_t length, int prot, int flags, int fd, off64_t offset) {
    ensure_init();
    if (is_vfd(fd)) return vfile_mmap_impl(addr, length, prot, flags, fd, (uint64_t)offset);
    return real_mmap64 ? real_mmap64(addr, length, prot, flags, fd, offset) : real_mmap(addr, length, prot, flags, fd, (off_t)offset);
}
