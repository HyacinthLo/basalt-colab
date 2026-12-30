#!/usr/bin/env python3
"""Surgical Colab G4 patches for Basalt v0.12.0+ (BASALT_COLAB_PATCH).

Applies cleanly to both upstream jesdga95/basalt v0.12.0 and the unified
HyacinthLo/basalt fork/mistral5-flash branch (v0.12.0 + Mistral 5 Flash 422B).
All patches except parallel cudaHostRegister are inert unless gated by their
BASALT_* environment variables, so a single `-DBASALT_MODELS=deepseek41,mistral5`
binary serves both DeepSeek-V4.1-Flash and Mistral 5 Flash cleanly.

Patches:
  1. src/models/deepseek41/model.cpp (BASALT_COLAB_ENGRAM_ENV):
     BASALT_ENGRAM_FILE separate path at offset 0, BASALT_ENGRAM_CACHE_MIB (0..4096 MiB),
     and BASALT_ENGRAM_INFLIGHT (1..1024, default 256).
  2. src/core/expert_tier.cpp (BASALT_COLAB_PUNCH_ON_READ):
     Credits punchable tmpfs backbone blocks (st_blocks*512 minus 2 GiB) into HostMemory
     in read_usable() and fails fast if experts spill to file while BASALT_PUNCH_FILE is active.
  3. src/core/loader.cpp (BASALT_COLAB_PUNCH_ON_READ):
     Two-wave barriered execution (Wave 1 VRAM -> punch, Wave 2 RAM -> punch) with
     inward-4K FALLOC_FL_PUNCH_HOLE on BASALT_PUNCH_FILE.
  4. serve/service_load.py (BASALT_COLAB_PUNCH_GUARD):
     Refuses unload and engine respawn once BASALT_PUNCH_FILE has punched tmpfs weights.
  5. src/ngram/ple_reader.cpp (BASALT_COLAB_ENGRAM_MMAP):
     Zero-copy mmap() (skipping redundant DirectFile/io_uring when full-table mmap succeeds),
     BASALT_ENGRAM_LAZY_OPEN=1, multi-window BASALT_ENGRAM_LAYOUT (ram + sparse ssd), and
     unified RowCache::insert() cache_skip filter.
  6. src/core/ram_load.cpp (BASALT_COLAB_RAM_PARALLEL_PIN):
     4-thread parallel cudaHostRegister across layer spans when unlimited.

Usage: python3 patch_basalt.py BASALT_SRC_DIR
"""
import os
import sys


def patch_file(src_dir, rel, marker, edits):
    path = os.path.join(src_dir, rel)
    if not os.path.isfile(path):
        sys.exit(f'[PATCH FAIL] {marker}: target file missing in Basalt tree: {rel}')
    with open(path, encoding='utf-8') as f:
        text = f.read()
    if marker in text:
        print(f'already patched {rel} ({marker})')
        return
    for idx, (old, new) in enumerate(edits, 1):
        count = text.count(old)
        if count != 1:
            first_line = old.strip().splitlines()[0][:120] if old.strip() else ''
            sys.exit(
                f'[PATCH FAIL] {marker} ({rel} edit #{idx}): expected 1 anchor match, got {count} '
                f'(first line: {first_line!r}). Upstream Basalt may have moved this code; '
                f'omit --basalt-ref to use the pinned manifest or update patch_basalt.py.'
            )
        text = text.replace(old, new, 1)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(f'patched {rel} ({marker})')


def patch_deepseek41_model(src):
    """Separate Engram file + configurable RowCache MiB (0..4096) & inflight depth (1..1024)."""
    patch_file(
        src,
        'src/models/deepseek41/model.cpp',
        'BASALT_COLAB_ENGRAM_ENV',
        [
            (
                '''    if (pack_.engram.present) {
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        // under --ple-io ram its RAM is taken and held here, before the context and the tier are sized, and its bytes
        // are a part of the start's one pass
        if (ple_ram) {
            if (!engram_ram_.open(e.path, e.file_offset, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, plan, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return false;
        } else {
            const auto cache_rows = (uint32_t) tiers_.ple_row_cache;
            bool known = false;
            const uint64_t budget = platform::ram_budget(&known, /*pinned=*/false);
            if (known && ngram::PleReader::cache_index_bytes(cache_rows) > budget) {
                err = "not enough RAM for --ple-row-cache";
                return false;
            }
            if (!engram_->open(e.path, e.file_offset, e.rows, 256, cache_rows, err, e.row_bytes)) return false;
        }
    }''',
                '''    if (pack_.engram.present) {
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        // BASALT_COLAB_ENGRAM_ENV: separate Engram path at offset 0, RowCache MiB (0..4096), inflight depth (1..1024).
        const char* engram_env = std::getenv("BASALT_ENGRAM_FILE");
        const std::string engram_path = (engram_env && *engram_env) ? std::string(engram_env) : e.path;
        const uint64_t engram_off = (engram_env && *engram_env) ? 0ull : e.file_offset;
        if (ple_ram) {
            if (!engram_ram_.open(engram_path, engram_off, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, plan, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return false;
        } else {
            uint64_t cache_rows = (uint32_t) tiers_.ple_row_cache;
            if (const char* cm = std::getenv("BASALT_ENGRAM_CACHE_MIB"); cm && *cm) {
                char* endp = nullptr;
                const long long mib = std::strtoll(cm, &endp, 10);
                if (endp != cm && mib >= 0) {
                    if (mib == 0) {
                        cache_rows = 0;
                    } else {
                        const uint64_t clamped_mib = std::min<uint64_t>((uint64_t) mib, 4096ull);
                        const uint64_t rb = std::max<uint32_t>(e.row_bytes, 1u);
                        cache_rows = std::min<uint64_t>(std::min<uint64_t>(e.rows, UINT32_MAX), (clamped_mib << 20) / rb) & ~7ull;
                    }
                }
            }
            bool known = false;
            const uint64_t budget = platform::ram_budget(&known, /*pinned=*/false);
            if (known && cache_rows > 0 && ngram::PleReader::cache_index_bytes((uint32_t) cache_rows) > budget) {
                err = "not enough RAM for --ple-row-cache";
                return false;
            }
            uint32_t inflight = 256u;
            if (const char* inf = std::getenv("BASALT_ENGRAM_INFLIGHT"); inf && *inf) {
                char* endp = nullptr;
                const long long v = std::strtoll(inf, &endp, 10);
                if (endp != inf && v >= 1) inflight = (uint32_t) std::min<long long>(v, 1024ll);
            }
            if (!engram_->open(engram_path, engram_off, e.rows, inflight, cache_rows, err, e.row_bytes)) return false;
        }
    }''',
            ),
        ],
    )


def patch_expert_tier(src):
    """Credit punchable tmpfs backbone blocks into HostMemory and fail fast if experts spill to file."""
    patch_file(
        src,
        'src/core/expert_tier.cpp',
        'BASALT_COLAB_PUNCH_ON_READ',
        [
            (
                '#include <cstring>',
                '#include <cstring>\n#ifdef __linux__\n#include <sys/stat.h>\n#endif',
            ),
            (
                '''    auto read_usable = [&] {
        const bool ok = platform::host_available_memory(hm);
        free_raw = ok ? hm.pinnable : 0;''',
                '''    auto read_usable = [&] {
        const bool ok = platform::host_available_memory(hm);
        // BASALT_COLAB_PUNCH_ON_READ: credit tmpfs backbone blocks that Loader::run will punch before RAM reads
#ifdef __linux__
        if (ok) {
            if (const char* pf = std::getenv("BASALT_PUNCH_FILE"); pf && *pf) {
                struct stat st{};
                if (::stat(pf, &st) == 0 && st.st_blocks > 0) {
                    const uint64_t phys = (uint64_t) st.st_blocks * 512ull;
                    constexpr uint64_t kKeepBytes = 2ull << 30;
                    if (phys > kKeepBytes) {
                        const uint64_t credit = phys - kKeepBytes;
                        const uint64_t total_ram = platform::total_physical_memory();
                        const uint64_t host_cap = total_ram > host_bytes_ ? total_ram - host_bytes_ : total_ram;
                        const uint64_t phys_cap = std::min(host_cap, hm.cgroup_limit);
                        auto add_cap = [&](uint64_t v, uint64_t cap) -> uint64_t {
                            if (v == ~uint64_t{0}) return v;
                            const uint64_t sum = (v > ~uint64_t{0} - credit) ? ~uint64_t{0} : v + credit;
                            return std::min(sum, cap);
                        };
                        hm.available = add_cap(hm.available, phys_cap);
                        hm.pinnable = add_cap(hm.pinnable, phys_cap);
                        if (hm.host_available > 0) hm.host_available = add_cap(hm.host_available, host_cap);
                        if (hm.host_pinnable > 0) hm.host_pinnable = add_cap(hm.host_pinnable, host_cap);
                        if (hm.cgroup_available != ~uint64_t{0}) hm.cgroup_available = add_cap(hm.cgroup_available, hm.cgroup_limit);
                        if (hm.ancestor_available != ~uint64_t{0}) hm.ancestor_available = add_cap(hm.ancestor_available, hm.ancestor_limit);
                        if (hm.physical_available > 0) hm.physical_available = add_cap(hm.physical_available, phys_cap);
                    }
                }
            }
        }
#endif
        free_raw = ok ? hm.pinnable : 0;''',
            ),
            (
                '''    // the CPU side: the file view, the per-layer formats, the pool
    if (homes_.file > 0) {''',
                '''    // the CPU side: the file view, the per-layer formats, the pool
    if (homes_.file > 0) {
        if (const char* pf = std::getenv("BASALT_PUNCH_FILE"); pf && *pf) {
            err = s_.name + ": " + std::to_string(homes_.file) +
                  " experts/layer spilled to file while BASALT_PUNCH_FILE is active (would read punched zeros)";
            return false;
        }''',
            ),
        ],
    )


def patch_loader(src):
    """Two-wave punch-on-read (BASALT_PUNCH_FILE) and ascending stream-order (BASALT_LOADER_STREAM_ORDER=1)."""
    patch_file(
        src,
        'src/core/loader.cpp',
        'BASALT_COLAB_PUNCH_ON_READ',
        [
            (
                '#include <cstring>',
                '#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#ifdef __linux__\n#include <fcntl.h>\n#include <sys/stat.h>\n#include <unistd.h>\n#endif',
            ),
            (
                '''    const size_t device_tasks = rounds[0].size();
    rounds[0].insert(rounds[0].end(), host_reads.begin(), host_reads.end());
    const int n_workers = (int) std::min<size_t>((size_t) m.threads, std::max(rounds[0].size(), rounds[1].size()));''',
                '''    // BASALT_COLAB_PUNCH_ON_READ: when punching a tmpfs model file on read, run
    // Wave 1 (VRAM) -> punch, then Wave 2 (RAM) -> punch.
    // BASALT_LOADER_STREAM_ORDER=1: merge VRAM + RAM reads into one ascending file-offset pass
    // so HTTP sliding-window prefetchers (basalt_vfile.so) hit ~100% sequential line rate.
    int punch_fd = -1;
    std::vector<bool> file_is_punch(handles.size(), false);
#ifdef __linux__
    if (const char* pf = std::getenv("BASALT_PUNCH_FILE"); pf && *pf) {
        struct stat target_st{};
        if (::stat(pf, &target_st) == 0) {
            bool any_match = false;
            for (size_t i = 0; i < handles.size(); ++i) {
                struct stat f_st{};
                const int fd_chk = handles[i]->buffered >= 0 ? handles[i]->buffered : handles[i]->direct;
                if (fd_chk >= 0 && ::fstat(fd_chk, &f_st) == 0 &&
                    f_st.st_dev == target_st.st_dev && f_st.st_ino == target_st.st_ino) {
                    file_is_punch[i] = true;
                    any_match = true;
                }
            }
            if (any_match) {
                punch_fd = ::open(pf, O_RDWR | O_CLOEXEC);
                if (punch_fd >= 0) early_ram = 0;
            }
        }
    }
#endif
    bool stream_order = false;
    if (punch_fd < 0) {
        const char* so = std::getenv("BASALT_LOADER_STREAM_ORDER");
        stream_order = (so && std::strcmp(so, "1") == 0);
    }
    const size_t device_tasks = rounds[0].size();
    std::vector<Task> punch_host_wave;
    if (punch_fd >= 0 && device_tasks > 0 && !host_reads.empty()) {
        punch_host_wave = std::move(host_reads);
    } else {
        rounds[0].insert(rounds[0].end(), host_reads.begin(), host_reads.end());
    }
    const size_t max_wave_tasks = std::max(std::max(rounds[0].size(), rounds[1].size()), punch_host_wave.size());
    const int n_workers = (int) std::min<size_t>((size_t) m.threads, max_wave_tasks);''',
            ),
            (
                '''    auto device_done = [&]() {
        if (device_tasks == rounds[0].size()) return;   // no RAM reads follow
        host_label(std::min(ram_next.load(), rounds[0].size() - 1));
        basalt::log::info("basalt loader", "the cards' share is read (%.2f GiB in %.1f s); RAM next",
                          (double) device_bytes / 1073741824.0,
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - run_t0).count());
    };''',
                '''    auto device_done = [&]() {
        if (device_tasks == rounds[0].size()) return;   // no RAM reads follow
        if (!stream_order) host_label(std::min(ram_next.load(), rounds[0].size() - 1));
        else LoadProgress::into("ram");
        basalt::log::info("basalt loader", "the cards' share is read (%.2f GiB in %.1f s); RAM next",
                          (double) device_bytes / 1073741824.0,
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - run_t0).count());
    };''',
            ),
            (
                '''        for (size_t ti = device_tasks; ti < rounds[0].size(); ++ti) {   // then host memory and the named parts, as queued
            const std::string part = part_of(items[rounds[0][ti].item]);
            if (std::find(stages.begin(), stages.end(), part) == stages.end()) stages.push_back(part);
        }
        LoadProgress::stages(stages);''',
                '''        for (size_t ti = device_tasks; ti < rounds[0].size(); ++ti) {   // then host memory and the named parts, as queued
            const std::string part = part_of(items[rounds[0][ti].item]);
            if (std::find(stages.begin(), stages.end(), part) == stages.end()) stages.push_back(part);
        }
        for (const Task& t : punch_host_wave) {
            const std::string part = part_of(items[t.item]);
            if (std::find(stages.begin(), stages.end(), part) == stages.end()) stages.push_back(part);
        }
        LoadProgress::stages(stages);''',
            ),
            (
                '''    auto take = [&](int wi, const std::vector<Task>& tasks, std::atomic<size_t>& next) -> size_t {
        if (&tasks != &rounds[0] || device_tasks == 0) return next.fetch_add(1);''',
                '''    if (stream_order && rounds[0].size() > 1) {
        std::stable_sort(rounds[0].begin(), rounds[0].end(), [&](const Task& a, const Task& b) {
            const LoadItem& ia = items[a.item];
            const LoadItem& ib = items[b.item];
            if (ia.file != ib.file) return ia.file < ib.file;
            return (ia.off + a.off) < (ib.off + b.off);
        });
        basalt::log::info("basalt loader", "stream-order: sorted %zu read tasks by ascending file offset", rounds[0].size());
    }
    auto take = [&](int wi, const std::vector<Task>& tasks, std::atomic<size_t>& next) -> size_t {
        if (&tasks != &rounds[0] || device_tasks == 0 || stream_order) return next.fetch_add(1);''',
            ),
            (
                '''            if (&tasks == &rounds[0] && ti >= device_tasks && device_left.load() == 0) host_label(ti);''',
                '''            if (&tasks == &rounds[0] && (stream_order ? items[t.item].host != nullptr : ti >= device_tasks) && device_left.load() == 0) host_label(ti);''',
            ),
            (
                '''            if (&tasks == &rounds[0] && ti < device_tasks) {
                card_placed(it.device);
                if (device_left.fetch_sub(1) == 1) device_done();
            }''',
                '''            if (&tasks == &rounds[0] && (stream_order ? items[t.item].dev != nullptr : ti < device_tasks)) {
                card_placed(it.device);
                if (device_left.fetch_sub(1) == 1) device_done();
            }''',
            ),
            (
                '''    for (const std::vector<Task>& tasks : rounds) {   // each round's copies are complete before the next round reads them
        if (&tasks == &rounds[1] && !failed.load())   // the reads have landed: the plan's steps, before the copies
            for (const auto& step : plan.steps()) {
                std::string e;
                if (!step(e)) { fail(e); break; }
            }
        if (tasks.empty() || failed.load()) continue;
        std::atomic<size_t> next{0};
        const int n = (int) std::min<size_t>((size_t) n_workers, tasks.size());
        std::vector<std::thread> pool;
        for (int i = 1; i < n; ++i) pool.emplace_back(work, i, std::cref(tasks), std::ref(next));
        work(0, tasks, next);
        for (auto& t : pool) t.join();
    }
    if (any_dev) (void) cudaSetDevice(prev_device);''',
                '''    auto run_wave = [&](const std::vector<Task>& wave) {
        if (wave.empty() || failed.load()) return;
        std::atomic<size_t> next{0};
        const int n = (int) std::min<size_t>((size_t) n_workers, wave.size());
        std::vector<std::thread> pool;
        for (int i = 1; i < n; ++i) pool.emplace_back(work, i, std::cref(wave), std::ref(next));
        work(0, wave, next);
        for (auto& t : pool) t.join();
    };
#ifdef __linux__
    using Span = std::pair<uint64_t, uint64_t>;
    auto collect_spans = [&](const std::vector<Task>& wave) {
        std::vector<Span> sp;
        for (const Task& t : wave) {
            const LoadItem& it = items[t.item];
            if (it.from == nullptr && it.file >= 0 && file_is_punch[(size_t) it.file] && t.len > 0)
                sp.emplace_back(it.off + t.off, it.off + t.off + t.len);
        }
        if (!sp.empty()) {
            std::sort(sp.begin(), sp.end());
            size_t w = 0;
            for (size_t i = 1; i < sp.size(); ++i) {
                if (sp[i].first <= sp[w].second) sp[w].second = std::max(sp[w].second, sp[i].second);
                else sp[++w] = sp[i];
            }
            sp.resize(w + 1);
        }
        return sp;
    };
    auto punch_spans = [&](const std::vector<Span>& sp, const std::vector<Span>& keep, const char* tag) {
        if (punch_fd < 0 || sp.empty()) return;
        uint64_t punched = 0;
        size_t ki = 0;
        auto do_punch = [&](uint64_t a, uint64_t b) {
            const uint64_t pa = (a + 4095ull) & ~4095ull;   // inward 4K alignment: never touches adjacent tensors
            const uint64_t pb = b & ~4095ull;
            if (pb > pa && ::fallocate(punch_fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                                       (off_t) pa, (off_t) (pb - pa)) == 0)
                punched += (pb - pa);
        };
        for (auto [a, b] : sp) {
            while (ki < keep.size() && keep[ki].second <= a) ++ki;
            size_t j = ki;
            uint64_t cur = a;
            while (j < keep.size() && keep[j].first < b) {
                if (keep[j].first > cur) do_punch(cur, keep[j].first);
                cur = std::max(cur, keep[j].second);
                if (cur >= b) break;
                ++j;
            }
            if (cur < b) do_punch(cur, b);
        }
        if (punched > 0)
            basalt::log::info("basalt loader", "punch-on-read (%s): freed %.2f GiB tmpfs",
                              tag, (double) punched / 1073741824.0);
    };
#endif

    run_wave(rounds[0]);
#ifdef __linux__
    if (punch_fd >= 0 && !failed.load()) {
        if (!punch_host_wave.empty()) {
            const auto dev_sp  = collect_spans(rounds[0]);
            const auto host_sp = collect_spans(punch_host_wave);
            punch_spans(dev_sp, host_sp, "after-vram");
            LoadProgress::into(part_of(items[punch_host_wave[0].item]));
            basalt::log::info("basalt loader", "the cards' share is read (%.2f GiB in %.1f s); RAM next",
                              (double) device_bytes / 1073741824.0,
                              std::chrono::duration<double>(std::chrono::steady_clock::now() - run_t0).count());
            run_wave(punch_host_wave);
            if (!failed.load()) punch_spans(host_sp, {}, "after-ram");
        } else {
            const auto all_sp = collect_spans(rounds[0]);
            punch_spans(all_sp, {}, "after-reads");
        }
    }
    if (punch_fd >= 0) ::close(punch_fd);
#endif

    if (!failed.load())   // the reads have landed: the plan's steps, before the copies
        for (const auto& step : plan.steps()) {
            std::string e;
            if (!step(e)) { fail(e); break; }
        }
    run_wave(rounds[1]);
    if (any_dev) (void) cudaSetDevice(prev_device);''',
            ),
        ],
    )


def patch_service_load(src):
    """Refuse unload and engine respawn once BASALT_PUNCH_FILE punched the tmpfs pack."""
    patch_file(
        src,
        'serve/service_load.py',
        'BASALT_COLAB_PUNCH_GUARD',
        [
            (
                'import subprocess\n',
                'import os\nimport subprocess\n',
            ),
            (
                '''        try:
            self._ensure_loaded()
            if self.on_loaded is not None:
                self.on_loaded()''',
                '''        try:
            self._ensure_loaded()
            if os.environ.get("BASALT_PUNCH_FILE"):
                self._punched_once = True
            if self.on_loaded is not None:
                self.on_loaded()''',
            ),
            (
                '''        if self.loaded():
            if self._vision_down():
                print("[server] restarting the vision encoder", flush=True)
                self.vision.restart()
            return''',
                '''        if self.loaded():
            if self._vision_down():
                print("[server] restarting the vision encoder", flush=True)
                self.vision.restart()
            return
        # BASALT_COLAB_PUNCH_GUARD: punched tmpfs weights cannot be re-read after an engine exit
        if os.environ.get("BASALT_PUNCH_FILE") and getattr(self, "_punched_once", False):
            raise EngineDied("model file was punched on read; restart the VM to reload")''',
            ),
            (
                '''        if not hasattr(self.engine, "unload"):
            return "unsupported"''',
                '''        if not hasattr(self.engine, "unload") or os.environ.get("BASALT_PUNCH_FILE"):
            return "unsupported"''',
            ),
        ],
    )


def patch_ple_reader(src):
    """PleReader zero-copy mmap(), lazy open, multi-window RAM+SSD layout, and RowCache skip filter."""
    patch_file(
        src,
        'src/ngram/ple_reader.cpp',
        'BASALT_COLAB_ENGRAM_MMAP',
        [
            (
                '#include <cstring>',
                '#include <cstdlib>\n#include <cstring>\n#include <fstream>\n#include <sstream>\n#ifdef __linux__\n#include <fcntl.h>\n#include <sys/mman.h>\n#include <sys/stat.h>\n#include <unistd.h>\n#endif',
            ),
            (
                '''    uint64_t sets = 0;
    uint64_t used = 0;''',
                '''    uint64_t sets = 0;
    uint64_t used = 0;
    std::vector<std::pair<uint32_t, uint32_t>> skip_ranges; // BASALT_COLAB_ENGRAM_MMAP: skip cold 4-gram admission''',
            ),
            (
                '''    const uint8_t* find(uint32_t row) { return touch(row, nullptr); }
    void insert(uint32_t row, const uint8_t* bytes) { touch(row, bytes); }''',
                '''    const uint8_t* find(uint32_t row) { return touch(row, nullptr); }
    void insert(uint32_t row, const uint8_t* bytes) {
        for (const auto& r : skip_ranges) {
            if (row >= r.first && row < r.second) return;
        }
        touch(row, bytes);
    }''',
            ),
            (
                '''struct PleReader::Impl {
    DirectFile file;''',
                '''struct PleReader::Impl {
    struct RamWindow {
        const uint8_t* ptr = nullptr;
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t len = 0;
    };
    DirectFile file;
    const uint8_t* mmap_head = nullptr;   // BASALT_COLAB_ENGRAM_MMAP: full-table tmpfs mmap
    uint64_t mmap_head_bytes = 0;
    std::vector<RamWindow> ram_windows;   // multi-window RAM mmap regions [lo, hi)
    bool lazy_pending = false;            // BASALT_ENGRAM_LAZY_OPEN: defer file/mmap until first issue()
    std::string open_path;
    std::string layout_path;

    void unmap_windows() {
#ifdef __linux__
        if (mmap_head != nullptr) {
            (void) ::munmap((void*) mmap_head, (size_t) mmap_head_bytes);
            mmap_head = nullptr;
            mmap_head_bytes = 0;
        }
        for (const auto& w : ram_windows) {
            if (w.ptr != nullptr && w.len > 0) (void) ::munmap((void*) w.ptr, (size_t) w.len);
        }
#endif
        ram_windows.clear();
    }

    bool ensure_opened(std::string& err) {
        if (!lazy_pending) return true;
        unmap_windows();
        cache.skip_ranges.clear();
        std::string ssd_path;
        struct PendingRam { std::string path; uint64_t lo; uint64_t hi; };
        std::vector<PendingRam> pending_ram;
        if (!layout_path.empty()) {
            std::ifstream in(layout_path);
            if (!in.is_open()) {
                err = "PleReader: cannot open BASALT_ENGRAM_LAYOUT " + layout_path;
                return false;
            }
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty() || line[0] == '#') continue;
                std::istringstream iss(line);
                std::string kind;
                if (!(iss >> kind)) continue;
                if (kind == "ssd") {
                    iss >> ssd_path;
                } else if (kind == "ram") {
                    PendingRam pr{};
                    if (iss >> pr.path >> pr.lo >> pr.hi && pr.hi > pr.lo) pending_ram.push_back(std::move(pr));
                } else if (kind == "cache_skip") {
                    uint32_t rlo = 0, rhi = 0;
                    if (iss >> rlo >> rhi && rhi > rlo) cache.skip_ranges.emplace_back(rlo, rhi);
                }
            }
        }
        const std::string backing = !layout_path.empty() ? ssd_path : open_path;
        if (!backing.empty()) {
            if (!file.open(backing, err, 0, platform::FileCache::BypassOnLinux)) return false;
            const uint64_t fsize = file.size();
            if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
                err = "PleReader: the table extends past the end of " + backing;
                file.close();
                return false;
            }
        }
#ifdef __linux__
        for (const auto& pr : pending_ram) {
            const uint64_t want = pr.hi - pr.lo;
            const int mfd = ::open(pr.path.c_str(), O_RDONLY | O_CLOEXEC);
            struct stat mst{};
            if (mfd < 0 || ::fstat(mfd, &mst) != 0 || (uint64_t) mst.st_size < want) {
                if (mfd >= 0) ::close(mfd);
                unmap_windows();
                file.close();
                err = "PleReader: cannot map RAM window " + pr.path;
                return false;
            }
            void* mp = ::mmap(nullptr, (size_t) want, PROT_READ, MAP_SHARED, mfd, 0);
            ::close(mfd);
            if (mp == MAP_FAILED) {
                unmap_windows();
                file.close();
                err = "PleReader: mmap failed for " + pr.path;
                return false;
            }
            (void) ::madvise(mp, (size_t) want, MADV_RANDOM);
            ram_windows.push_back(RamWindow{(const uint8_t*) mp, pr.lo, pr.hi, want});
        }
#endif
        if (!file.is_open() && ram_windows.empty()) {
            err = "PleReader: lazy layout configured neither ssd nor ram windows";
            return false;
        }
        lazy_pending = false;
        return true;
    }''',
            ),
            (
                '''    double keepalive_due(double now) const {
        if (keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;''',
                '''    double keepalive_due(double now) const {
        if (lazy_pending || !file.is_open() || keep_us <= 0 || !error.empty() || last_issue_us <= 0 || now - last_issue_us > keep_window_us) return -1;''',
            ),
            (
                '''    if (!impl_->file.open(path, err, 0, platform::FileCache::BypassOnLinux, backing_fd)) return false;
    impl_->row_bytes = row_bytes;
    const uint64_t fsize = impl_->file.size();
    if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
        err = "PleReader: the table extends past the end of " + path;
        close();
        return false;
    }''',
                '''    impl_->row_bytes = row_bytes;
    impl_->open_path = path;
    impl_->layout_path.clear();
    impl_->lazy_pending = false;
    const char* lazy_env = std::getenv("BASALT_ENGRAM_LAZY_OPEN");
    const char* layout_env = std::getenv("BASALT_ENGRAM_LAYOUT");
    const bool want_lazy = (lazy_env && std::strcmp(lazy_env, "1") == 0);
    if (want_lazy) {
        if (layout_env && *layout_env) impl_->layout_path = layout_env;
        impl_->lazy_pending = true;
    } else {
#ifdef __linux__
        // Map full tmpfs table directly and skip redundant DirectFile + 512-entry io_uring init when covered.
        {
            const char* mm_env = std::getenv("BASALT_ENGRAM_MMAP");
            const bool want_mm = (table_offset == 0) &&
                ((mm_env && std::strcmp(mm_env, "1") == 0) ||
                 ((!mm_env || std::strcmp(mm_env, "0") != 0) && path.rfind("/mnt/ram/", 0) == 0));
            if (want_mm) {
                const int mfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                struct stat mst{};
                if (mfd >= 0 && ::fstat(mfd, &mst) == 0 && mst.st_size > 0) {
                    const uint64_t fsize = (uint64_t) mst.st_size;
                    if (n_rows <= fsize / (uint64_t) row_bytes) {
                        void* mp = ::mmap(nullptr, (size_t) fsize, PROT_READ, MAP_SHARED, mfd, 0);
                        if (mp != MAP_FAILED) {
                            impl_->mmap_head = (const uint8_t*) mp;
                            impl_->mmap_head_bytes = fsize;
                            (void) ::madvise(mp, (size_t) fsize, MADV_RANDOM);
                        }
                    }
                }
                if (mfd >= 0) ::close(mfd);
            }
        }
#endif
        if (impl_->mmap_head == nullptr) {
            if (!impl_->file.open(path, err, 0, platform::FileCache::BypassOnLinux, backing_fd)) return false;
            const uint64_t fsize = impl_->file.size();
            if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
                err = "PleReader: the table extends past the end of " + path;
                close();
                return false;
            }
        }
    }''',
            ),
            (
                '''    m.file.close();
    m.mapped_data = nullptr;
    m.ram_mode = false;''',
                '''    m.unmap_windows();
    m.lazy_pending = false;
    m.cache.skip_ranges.clear();
    m.file.close();
    m.mapped_data = nullptr;
    m.ram_mode = false;''',
            ),
            (
                '''bool PleReader::is_open() const { return impl_->ram_mode || impl_->file.is_open(); }''',
                '''bool PleReader::is_open() const { return impl_->ram_mode || impl_->file.is_open() || impl_->lazy_pending || impl_->mmap_head != nullptr || !impl_->ram_windows.empty(); }''',
            ),
            (
                '''    const uint32_t rb = m.row_bytes;
    for (size_t i = 0; i < n; ++i) {''',
                '''    if (m.lazy_pending) {
        std::string lerr;
        if (!m.ensure_opened(lerr)) {
            if (m.error.empty()) m.error = lerr.empty() ? "PleReader: lazy open failed" : lerr;
            m.tickets[id].pending = 0;
            lk.unlock();
            m.signal_done();
            return Ticket{id};
        }
    }
    const uint32_t rb = m.row_bytes;
    for (size_t i = 0; i < n; ++i) {''',
            ),
            (
                '''        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }
        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;''',
                '''        const uint64_t at = m.table_offset + (uint64_t) rows[i] * rb;
        if (m.mmap_head != nullptr && at + rb <= m.mmap_head_bytes) {
            std::memcpy(dst, m.mmap_head + at, rb);
            ++m.stats.cache_hits;
            continue;
        }
        bool win_hit = false;
        for (const auto& w : m.ram_windows) {
            if (at >= w.lo && at + rb <= w.hi) {
                std::memcpy(dst, w.ptr + (at - w.lo), rb);
                ++m.stats.cache_hits;
                win_hit = true;
                break;
            }
        }
        if (win_hit) continue;
        if (const uint8_t* hit = m.cache.find(rows[i])) {
            std::memcpy(dst, hit, rb);
            ++m.stats.cache_hits;
            continue;
        }''',
            ),
            (
                '''    // the ticket is known before its reads are planned; it completes once every page it counts is read
    m.tickets[id].pending = 1;
    lk.unlock();''',
                '''    if (!m.file.is_open()) {
        if (m.error.empty()) m.error = "PleReader: row missed RAM windows with no SSD backing";
        m.tickets[id].pending = 0;
        lk.unlock();
        m.signal_done();
        return Ticket{id};
    }
    // the ticket is known before its reads are planned; it completes once every page it counts is read
    m.tickets[id].pending = 1;
    lk.unlock();''',
            ),
        ],
    )


def patch_ram_load(src):
    """4-thread parallel cudaHostRegister across layer spans when unlimited."""
    patch_file(
        src,
        'src/core/ram_load.cpp',
        'BASALT_COLAB_RAM_PARALLEL_PIN',
        [
            (
                '''    } else {
        uint64_t total = 0;
        for (size_t i = 0; i < n; ++i)
            if (spans[i] != nullptr) total += ram_padded(bytes[i]);
        const bool limited = known && budget < total;
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            const bool room = !limited || (pinned <= budget && padded <= budget - pinned);
            pins[i] = pin_ram(spans[i], room ? padded : 0, bytes[i], {}, mapped);
            pinned += pins[i].registered_bytes;
        }
    }
    return pins;''',
                '''    } else {
        uint64_t total = 0;
        for (size_t i = 0; i < n; ++i)
            if (spans[i] != nullptr) total += ram_padded(bytes[i]);
        const bool limited = known && budget < total;
        // BASALT_COLAB_RAM_PARALLEL_PIN: parallelize cudaHostRegister across 4 threads when unlimited
        if (!limited && n >= 4) {
            int cur_dev = 0;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) { (void) cudaGetLastError(); cur_dev = 0; }
            std::atomic<size_t> next{0};
            const size_t nw = std::min<size_t>(4, n);
            auto worker = [&] {
                (void) cudaSetDevice(cur_dev);
                for (;;) {
                    const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n) break;
                    if (spans[i] == nullptr) continue;
                    pins[i] = pin_ram(spans[i], ram_padded(bytes[i]), bytes[i], {}, mapped);
                }
            };
            std::vector<std::thread> threads;
            threads.reserve(nw > 0 ? nw - 1 : 0);
            for (size_t w = 1; w < nw; ++w) threads.emplace_back(worker);
            worker();
            for (auto& t : threads) t.join();
            return pins;
        }
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            const bool room = !limited || (pinned <= budget && padded <= budget - pinned);
            pins[i] = pin_ram(spans[i], room ? padded : 0, bytes[i], {}, mapped);
            pinned += pins[i].registered_bytes;
        }
    }
    return pins;''',
            ),
        ],
    )


PATCHES = (
    patch_deepseek41_model,
    patch_expert_tier,
    patch_loader,
    patch_service_load,
    patch_ple_reader,
    patch_ram_load,
)


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: python3 patch_basalt.py BASALT_SRC_DIR')
    src = sys.argv[1]
    for fn in PATCHES:
        fn(src)


if __name__ == '__main__':
    main()
