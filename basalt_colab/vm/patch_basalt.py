#!/usr/bin/env python3
"""Surgical Colab G4 patches for Basalt v0.12.0+ (BASALT_COLAB_PATCH).

Applies cleanly to both upstream jesdga95/basalt v0.12.0 and the unified
HyacinthLo/basalt fork/mistral5-flash branch (v0.12.0 + Mistral 5 Flash 422B).
All patches except parallel cudaHostRegister are inert unless gated by their
BASALT_* environment variables, so a single `-DBASALT_MODELS=deepseek41,mistral5`
binary serves both DeepSeek-V4.1-Flash and Mistral 5 Flash cleanly.

Note: Basalt v0.6.0 upstreamed O_DIRECT->EINVAL tmpfs fallback (#835) and alloc_ram
MADV_HUGEPAGE (#834). Remaining patches enable zero-SSD-expert ~90s boot and
multi-window lazy Engram on Colab G4:
  1. src/models/deepseek41/model.cpp (BASALT_COLAB_ENGRAM_ENV):
     BASALT_ENGRAM_FILE separate path at offset 0, BASALT_ENGRAM_CACHE_MIB (0..4096 MiB),
     and BASALT_ENGRAM_INFLIGHT (1..1024, default 256).
  2. src/platform/direct_file_posix.cpp (BASALT_COLAB_ENGRAM_SPLIT):
     Legacy split head+tail file support when BASALT_ENGRAM_TAIL_FILE is set.
  3a. src/core/expert_tier.cpp (BASALT_COLAB_PUNCH_ON_READ):
     Credits punchable tmpfs backbone blocks (st_blocks*512 minus 2 GiB) into HostMemory
     in read_usable() and fails fast if experts spill to file while BASALT_PUNCH_FILE is active.
  3b. src/core/loader.cpp (BASALT_COLAB_PUNCH_ON_READ + BASALT_COLAB_WAVE_FETCH):
     Two-wave barriered execution + inward-4K FALLOC_FL_PUNCH_HOLE on BASALT_PUNCH_FILE.
     When BASALT_WAVE_FETCH_CMD + BASALT_EXPERTS_RANGE are opted in (dormant by default),
     clips spans strictly to [experts_lo, experts_hi) and streams Wave 2 RAM experts in
     bounded ascending-offset micro-waves (fetch -> load -> punch, 0 bytes backbone on SSD).
  4. serve/service_load.py (BASALT_COLAB_PUNCH_GUARD):
     Refuses unload and engine respawn once BASALT_PUNCH_FILE has punched tmpfs weights.
  5. src/ngram/ple_reader.cpp (BASALT_COLAB_ENGRAM_MMAP):
     Zero-copy mmap(), BASALT_ENGRAM_LAZY_OPEN=1, multi-window BASALT_ENGRAM_LAYOUT
     (ram + logical full-size sparse ssd), and unified RowCache::insert() cache_skip filter.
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
    open(path, 'w', encoding='utf-8').write(text)
    print(f'patched {rel} ({marker})')


def main():
    if len(sys.argv) != 2:
        sys.exit('usage: python3 patch_basalt.py BASALT_SRC_DIR')
    src = sys.argv[1]

    # 1. Separate Engram file + configurable RowCache MiB (0..4096) & inflight depth (1..1024)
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
        // BASALT_COLAB_ENGRAM_ENV + BASALT_COLAB_ENGRAM_TAIL_CACHE:
        // separate Engram path at offset 0, RowCache size in MiB (0..4096), and inflight depth (1..1024).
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

    # 2. DirectFile legacy split Engram tail support (BASALT_COLAB_ENGRAM_SPLIT)
    #    (O_DIRECT -> EINVAL tmpfs fallback is native in Basalt v0.6.0 via #835;
    #     POSIX backend moved to src/platform/direct_file_posix.cpp in v0.12.0)
    patch_file(
        src,
        'src/platform/direct_file_posix.cpp',
        'BASALT_COLAB_ENGRAM_SPLIT',
        [
            (
                '''struct DirectFile::Impl {
    int fd = -1;
    bool no_buffering = false;
    bool writable = false;
    std::atomic<uint64_t> size{0};''',
                '''struct DirectFile::Impl {
    int fd = -1;
    int fd2 = -1; // BASALT_COLAB_ENGRAM_SPLIT: optional legacy tail file for split Engram
    uint64_t split_bytes = 0;
    bool no_buffering = false;
    bool writable = false;
    std::atomic<uint64_t> size{0};''',
            ),
            (
                '''                const ssize_t got = pread(fd, dst + total, p.length - total, (off_t) (p.offset + total));''',
                '''                const uint64_t cur_off = p.offset + total;
                const bool in_tail = (fd2 >= 0 && cur_off >= split_bytes);
                const ssize_t got = pread(in_tail ? fd2 : fd, dst + total, p.length - total,
                                          (off_t) (in_tail ? cur_off - split_bytes : cur_off));''',
            ),
            (
                '''    if (impl_->fd < 0) {
        impl_->no_buffering = false;
        err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
    return finish_open(path, err, workers);''',
                '''    if (impl_->fd < 0) {
        impl_->no_buffering = false;
        err = "DirectFile: cannot open " + path + " (" + os_error_text((uint32_t) errno) + ")";
        return false;
    }
    const char* eng_head = std::getenv("BASALT_ENGRAM_FILE");
    const char* eng_tail = std::getenv("BASALT_ENGRAM_TAIL_FILE");
    if (eng_head && *eng_head && eng_tail && *eng_tail && path == eng_head) {
        impl_->fd2 = ::open(eng_tail, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (impl_->fd2 < 0 && errno == EINVAL) {
            impl_->fd2 = ::open(eng_tail, O_RDONLY | O_CLOEXEC);
        }
        if (impl_->fd2 < 0) {
            err = "DirectFile: cannot open split tail " + std::string(eng_tail);
            close();
            return false;
        }
    }
    return finish_open(path, err, workers);''',
            ),
            (
                '''    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size.store((uint64_t) st.st_size, std::memory_order_release);
#if defined(BASALT_HAS_IO_URING)
    if (impl_->uring.init(512)) return true;
#endif''',
                '''    if (fstat(impl_->fd, &st) != 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    uint64_t total_sz = (uint64_t) st.st_size;
    if (impl_->fd2 >= 0) {
        struct stat st2{};
        if (fstat(impl_->fd2, &st2) != 0) { err = "DirectFile: cannot size split tail"; close(); return false; }
        if (total_sz % alignment() != 0) { err = "DirectFile: split head size must be page-aligned"; close(); return false; }
        impl_->split_bytes = total_sz;
        total_sz += (uint64_t) st2.st_size;
    }
    impl_->size.store(total_sz, std::memory_order_release);
#if defined(BASALT_HAS_IO_URING)
    if (impl_->fd2 < 0 && impl_->uring.init(512)) return true;
#endif''',
            ),
            (
                '''    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->no_buffering = false;
    impl_->writable = false;
    impl_->size.store(0, std::memory_order_release);''',
                '''    if (impl_->fd >= 0) ::close(impl_->fd);
    if (impl_->fd2 >= 0) ::close(impl_->fd2);
    impl_->fd = -1;
    impl_->fd2 = -1;
    impl_->split_bytes = 0;
    impl_->no_buffering = false;
    impl_->writable = false;
    impl_->size.store(0, std::memory_order_release);''',
            ),
        ],
    )

    # 3a. ExpertTier: credit punchable tmpfs backbone bytes into HostMemory when BASALT_PUNCH_FILE is active,
    #     and fail fast if any experts spill to file while BASALT_PUNCH_FILE is active (would read punched zeros).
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

    # 3b. Loader: two-wave barriered execution + inward-4K fallocate(PUNCH_HOLE) + Stage 1 Micro-Wave
    #     (BASALT_COLAB_PUNCH_ON_READ + BASALT_COLAB_WAVE_FETCH; wave hook dormant unless BASALT_WAVE_FETCH_CMD is set)
    patch_file(
        src,
        'src/core/loader.cpp',
        'BASALT_COLAB_PUNCH_ON_READ',
        [
            (
                '#include <cstring>',
                '#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <fstream>\n#ifdef __linux__\n#include <fcntl.h>\n#include <sys/stat.h>\n#include <sys/wait.h>\n#include <unistd.h>\n#endif',
            ),
            (
                '''    const size_t device_tasks = rounds[0].size();
    rounds[0].insert(rounds[0].end(), host_reads.begin(), host_reads.end());
    const int n_workers = (int) std::min<size_t>((size_t) m.threads, std::max(rounds[0].size(), rounds[1].size()));''',
                '''    // BASALT_COLAB_PUNCH_ON_READ + BASALT_COLAB_WAVE_FETCH:
    // When punching a tmpfs model file on read, run Wave 1 (VRAM) -> punch, then Wave 2 (RAM) -> punch.
    // When BASALT_WAVE_FETCH_CMD + BASALT_EXPERTS_RANGE are also set (Stage 1 micro-wave, opt-in), stream ONLY
    // [experts_lo, experts_hi) on demand (never touching pre-fetched dense), sorting Wave 2 by ascending
    // file offset and executing in bounded micro-waves (0 bytes backbone on SSD).
    int punch_fd = -1;
    std::vector<bool> file_is_punch(handles.size(), false);
    std::string wave_fetch_cmd;
    uint64_t experts_lo = 0, experts_hi = 0;
    uint64_t wave_chunk_bytes = 12ull << 30;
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
    if (punch_fd >= 0) {
        const char* wf = std::getenv("BASALT_WAVE_FETCH_CMD");
        const char* er = std::getenv("BASALT_EXPERTS_RANGE");
        if (wf && *wf && er && *er) {
            unsigned long long elo = 0, ehi = 0;
            if (std::sscanf(er, "%llu:%llu", &elo, &ehi) == 2 && ehi > elo) {
                wave_fetch_cmd = wf;
                experts_lo = (uint64_t) elo;
                experts_hi = (uint64_t) ehi;
            }
        }
        if (const char* cg = std::getenv("BASALT_WAVE_CHUNK_GIB"); cg && *cg) {
            char* endp = nullptr;
            const long long v = std::strtoll(cg, &endp, 10);
            if (endp != cg && v >= 4) {
                wave_chunk_bytes = (uint64_t) std::min<long long>(v, 64ll) << 30;
            }
        }
    }
#endif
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
    auto merge_spans = [](std::vector<Span>& sp) {
        if (sp.empty()) return;
        std::sort(sp.begin(), sp.end());
        size_t w = 0;
        for (size_t i = 1; i < sp.size(); ++i) {
            if (sp[i].first <= sp[w].second) sp[w].second = std::max(sp[w].second, sp[i].second);
            else sp[++w] = sp[i];
        }
        sp.resize(w + 1);
    };
    auto collect_spans = [&](const std::vector<Task>& wave, size_t from = 0, size_t to = SIZE_MAX) {
        std::vector<Span> sp;
        const size_t end = std::min(to, wave.size());
        for (size_t i = from; i < end; ++i) {
            const Task& t = wave[i];
            const LoadItem& it = items[t.item];
            if (it.from == nullptr && it.file >= 0 && file_is_punch[(size_t) it.file] && t.len > 0)
                sp.emplace_back(it.off + t.off, it.off + t.off + t.len);
        }
        merge_spans(sp);
        return sp;
    };
    auto clip_spans = [&](const std::vector<Span>& sp, uint64_t lo, uint64_t hi) {
        std::vector<Span> out;
        for (auto [a, b] : sp) {
            const uint64_t ca = std::max(a, lo);
            const uint64_t cb = std::min(b, hi);
            if (cb > ca) out.emplace_back(ca, cb);
        }
        merge_spans(out);
        return out;
    };
    auto invoke_wave_fetch = [&](const std::vector<Span>& sp, const std::string& tag) {
        if (wave_fetch_cmd.empty() || sp.empty() || failed.load()) return;
        const std::string jpath = "/tmp/basalt_wave_" + std::to_string((long long) ::getpid()) + "_" + tag + ".json";
        {
            std::ofstream out(jpath);
            if (!out.is_open()) {
                fail("BASALT_WAVE_FETCH_CMD: cannot write spans JSON " + jpath);
                return;
            }
            out << "[";
            for (size_t i = 0; i < sp.size(); ++i) {
                if (i > 0) out << ",";
                out << "[" << sp[i].first << "," << sp[i].second << "]";
            }
            out << "]\\n";
        }
        uint64_t total_b = 0;
        for (auto [a, b] : sp) total_b += (b - a);
        basalt::log::info("basalt loader", "wave fetch (%s): %.2f GiB across %zu span(s)",
                          tag.c_str(), (double) total_b / 1073741824.0, sp.size());
        const pid_t pid = ::fork();
        if (pid < 0) {
            (void) ::unlink(jpath.c_str());
            fail("BASALT_WAVE_FETCH_CMD: fork failed");
            return;
        }
        if (pid == 0) {
            if (::access(wave_fetch_cmd.c_str(), X_OK) == 0) {
                char* argv[] = {
                    const_cast<char*>(wave_fetch_cmd.c_str()),
                    const_cast<char*>(jpath.c_str()),
                    const_cast<char*>(tag.c_str()),
                    nullptr,
                };
                ::execv(wave_fetch_cmd.c_str(), argv);
            } else {
                char bash_bin[] = "/bin/bash";
                char* argv[] = {
                    bash_bin,
                    const_cast<char*>(wave_fetch_cmd.c_str()),
                    const_cast<char*>(jpath.c_str()),
                    const_cast<char*>(tag.c_str()),
                    nullptr,
                };
                ::execv(bash_bin, argv);
            }
            ::_exit(127);
        }
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) { status = 1; break; }
        }
        (void) ::unlink(jpath.c_str());
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            fail("BASALT_WAVE_FETCH_CMD failed (" + tag + ", rc=" +
                 std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1) + ")");
        }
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

#ifdef __linux__
    if (punch_fd >= 0 && !wave_fetch_cmd.empty() && !failed.load()) {
        const auto dev_fetch = clip_spans(collect_spans(rounds[0]), experts_lo, experts_hi);
        invoke_wave_fetch(dev_fetch, "wave1");
    }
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
            if (!wave_fetch_cmd.empty()) {
                // Sort RAM expert reads by ascending file byte offset so micro-waves coalesce HTTP ranges
                // and keep punched byte intervals strictly monotonic.
                std::stable_sort(punch_host_wave.begin(), punch_host_wave.end(), [&](const Task& a, const Task& b) {
                    const uint64_t oa = items[a.item].off + a.off;
                    const uint64_t ob = items[b.item].off + b.off;
                    return oa < ob;
                });
                size_t pos = 0;
                size_t wave_idx = 0;
                while (pos < punch_host_wave.size() && !failed.load()) {
                    size_t end = pos;
                    uint64_t acc = 0;
                    while (end < punch_host_wave.size()) {
                        const uint64_t len = punch_host_wave[end].len;
                        if (end > pos && acc + len > wave_chunk_bytes) break;
                        acc += len;
                        ++end;
                    }
                    std::vector<Task> sub_wave(punch_host_wave.begin() + (ptrdiff_t) pos,
                                               punch_host_wave.begin() + (ptrdiff_t) end);
                    const auto sub_sp = collect_spans(sub_wave);
                    const auto sub_fetch = clip_spans(sub_sp, experts_lo, experts_hi);
                    invoke_wave_fetch(sub_fetch, "wave2_" + std::to_string(wave_idx));
                    run_wave(sub_wave);
                    if (!failed.load()) {
                        const auto future_sp = collect_spans(punch_host_wave, end);
                        punch_spans(sub_sp, future_sp, "after-ram-wave");
                    }
                    pos = end;
                    ++wave_idx;
                }
            } else {
                run_wave(punch_host_wave);
                if (!failed.load()) punch_spans(host_sp, {}, "after-ram");
            }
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

    # 4. Serve guard: refuse unload and refuse engine respawn after BASALT_PUNCH_FILE punched the tmpfs pack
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

    # 5. PleReader RAM zero-copy mmap(), multi-window RAM+sparse-SSD layout, lazy open, and RowCache skip filter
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
    const uint8_t* mmap_head = nullptr;   // BASALT_COLAB_ENGRAM_MMAP: legacy prefix tmpfs Engram head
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
        if (!impl_->file.open(path, err, 0, platform::FileCache::BypassOnLinux, backing_fd)) return false;
        const uint64_t fsize = impl_->file.size();
        if (table_offset > fsize || n_rows > (fsize - table_offset) / (uint64_t) row_bytes) {
            err = "PleReader: the table extends past the end of " + path;
            close();
            return false;
        }
#ifdef __linux__
        {
            const char* mm_env = std::getenv("BASALT_ENGRAM_MMAP");
            const bool want_mm = (table_offset == 0) &&
                ((mm_env && std::strcmp(mm_env, "1") == 0) ||
                 ((!mm_env || std::strcmp(mm_env, "0") != 0) && path.rfind("/mnt/ram/", 0) == 0));
            if (want_mm) {
                const int mfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
                struct stat mst{};
                if (mfd >= 0 && ::fstat(mfd, &mst) == 0 && mst.st_size > 0) {
                    void* mp = ::mmap(nullptr, (size_t) mst.st_size, PROT_READ, MAP_SHARED, mfd, 0);
                    if (mp != MAP_FAILED) {
                        impl_->mmap_head = (const uint8_t*) mp;
                        impl_->mmap_head_bytes = (uint64_t) mst.st_size;
                        (void) ::madvise(mp, (size_t) mst.st_size, MADV_RANDOM);
                    }
                }
                if (mfd >= 0) ::close(mfd);
            }
        }
#endif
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
                '''bool PleReader::is_open() const { return impl_->ram_mode || impl_->file.is_open() || impl_->lazy_pending || !impl_->ram_windows.empty(); }''',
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

    # 6. Parallel cudaHostRegister across layer spans (BASALT_COLAB_RAM_PARALLEL_PIN)
    #    (MADV_HUGEPAGE on alloc_ram is native in Basalt v0.6.0 via #834)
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


if __name__ == '__main__':
    main()
