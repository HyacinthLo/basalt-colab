# Architecture & Engineering

Technical design of `basalt-colab` on Google Colab G4 (RTX PRO 6000 Blackwell 96 GB VRAM, ~176 GiB usable host RAM, ~220 GiB `/content` disk) with **Basalt v0.12.0** (unified `deepseek41,mistral5` `sm_120` build).

---

## 1. Adaptive Storage & Staging Pipeline (`vm/boot.sh`)

Before planning storage, `boot.sh` runs a **Stage 0** probe over `/proc/mounts` for any writable local `ext4`/`xfs`/`btrfs` volume with `>= 120 GiB` free and `> 600 MiB/s` synced write speed (setting `SSD_DIR` and `CONV_CACHE_DIR`; falling back to `/content`).

### DeepSeek-V4.1-Flash (`deepseek41`)

[`basalt_jobs.py`](../basalt_colab/vm/basalt_jobs.py) reads the remote 64 KiB `BASALTMF v2/v3` header (plus `meta` JSON for hybrid packs) via HTTP Range and picks a **zero-SSD-expert** staging plan:

1. **`ram+ram` (`ud-iq1_m` [1214 default] / `1017-ud-iq1_m`, 139.1 GiB backbone + 103.0 GiB `IQ4_NL` Engram; and `stq-1.75` [1214 STQ], 129.3 GiB backbone + streaming `Q6_K→Q5_K` `125.9 GiB` Engram):**
   - Streams the backbone into `/mnt/ram/model.basalt` (~3.5–4.1 GiB/s via `pfetch.py`), shrinks it via punch-on-read during `POST /v1/load`, then streams 100% of Engram into `/mnt/ram/engram.bin` (zero-copy `mmap()`, `RowCache` disabled). **0 SSD I/O.**
   - For `150.21 GiB` `Q6_K` Engram packs whose backbone fits tmpfs (`stq-1.75` / custom 1214 STQ packs), [`basalt_jobs.py`](../basalt_colab/vm/basalt_jobs.py) automatically patches `meta.engram` in-place (+ refreshes `meta` SHA-256) and pipes `pfetch.py` chunks through [`engram_transcode.c`](../basalt_colab/vm/engram_transcode.c) (`Q6_K→Q5_K` `125.89 GiB`, `cos=0.9993` / `28.4 dB`, or `Q4_K` `103.0 GiB` when tighter VM RAM or larger `ctx`/`max_running` needs extra RAM headroom), eliminating Colab's `2,100 IOPS` cold-prefill bottleneck from a single upstream URL (`BASALT_ENGRAM_TRANSCODE=off` opts back into raw `Q6_K` `ram+hybrid`).
   - **Measured on Colab G4 (`Basalt v0.10.0` + `1214 UD-IQ1_M`):** `88s` VM cold boot (`9s` prebuilt + `uv.lock` sync, `2s` 80/80 abliterate, `10.7s` load placing `80.6 GiB` VRAM [`2.4s`] + `51.3 GiB` pinned RAM [`7.9s`], `model.basalt` punched to `1.6 GiB`, `32s` Engram); `191.9 tok/s` sustained 512-tok codegen (`97.5%` VRAM hit, `0.6%` PCIe, `acc=72%`), `208.2 tok/s` parallel tool calls (`94.6%` VRAM hit, `0.85s`), `167.5 tok/s` `/v1/messages`, `178.6 tok/s` single & adjacent 2-image dynamic vision (`520 ms` / `474 ms` encode), single-channel Codex `/v1/responses` thinking verified, `0 ms` Engram overhead.
   - **Measured on Colab G4 (`Basalt v0.12.0` + `1214 STQ-1.75` full-RAM `Q5_K` vs raw `Q6_K` `ram+hybrid`):** `168s` VM cold boot (`20s` prebuilt + `engram_transcode.c` build, `67.1s @ 2,070 MB/s` backbone, `4s` 80/80 `MXFP8` abliterate [`max_ratio_err=0.0023`], `8.8s` load placing `84.4 GiB` VRAM [`252/384` experts] + `37.5 GiB` pinned RAM [`132/384` experts], `model.basalt` punched to `2.2 GiB`, `77.6s @ 2,079 MB/s` network-bound `Q6_K→Q5_K` streaming transcode -> `125.89 GiB` in `/mnt/ram/engram.bin`, `4.25 GiB` free RAM post-boot / `3.75 GiB` after 13.2K prefill, `0` swap, `0` SSD). Cut 13.2K cold prefill from `12.40s` (`25,815` SSD reads) to **`2.74s` (`4,829 tok/s`, `0 ms` Engram I/O, 4.53× faster)**, 3.4K cold prefill from `7.55s` to **`1.61s` (4.70× faster)**, and boosted decode by `+6.6%` to `+37.6%` across all 11 workloads (mean `160.6 tok/s`, English code/JSON `173–183 tok/s`, Chinese `120–150 tok/s`).
2. **`ram+hybrid` (`ud-iq2_xxs` [1017], 162.85 GiB backbone + 103.0 GiB `IQ4_NL` Engram):**
   - Streams the backbone to `/mnt/ram/model.basalt` while downloading the predicted sparse SSD Engram subset (`$SSD_DIR/engram_tail.bin`) **in parallel at `t = 2s`** (hidden behind backbone download & load).
   - After `POST /v1/load` + punch-on-read reclaims `/mnt/ram/model.basalt` to `1.6 GiB`, `basalt_jobs.py --finalize-engram` reads real `/proc/meminfo` `MemAvailable` (preserving `>= 5 GiB` safety reserve) and maps compact `/mnt/ram/engram_*.bin` windows.
   - **Measured on Colab G4 (`Basalt v0.6.1`):** `211/384` VRAM expert tier (`179` beside prompt workspaces) + pinned RAM homes (`0` on SSD, `4,366 MiB` free VRAM post-load, `1,256 MiB` free after 9.4K prefill); `80.12 GiB` in 2 RAM windows (100% of Layer 1 + Layer 14 3/4-gram) + `22.88 GiB` Layer 14 2-gram on sparse SSD + `4 GiB` `RowCache` (`4.3 GiB` available RAM; `94.5–95.4%` decode VRAM hit; `1.3–1.9%` PCIe; `2,045.2 tok/s` 9.4K prefill with `wait=0, dequant=0, host=0`).
3. **Fail-fast guard:** Packs whose backbone exceeds `VRAM + RAM` zero-SSD-expert capacity (e.g., `NVFP4`, ~294 GiB backbone) are rejected in ~1s before spending CU.

### Mistral 5 Flash (`mistral5-flash`, 422B MXFP4)

[`stage_flash.py`](../basalt_colab/vm/stage_flash.py) + [`basalt_vfile.c`](../basalt_colab/vm/basalt_vfile.c) adaptively stages the `227.62 GiB` `BASALTMF v2` pack without overflowing Colab G4's ~220 GiB `/content` disk or tmpfs:

- **`nvme-direct`** when a writable local volume has `>= pack_size + 12 GiB` free.
- **`ld_preload` (`libbasalt_vfile.so`)** on standard Colab G4: caches `head.bin` (`[0, exp_off)`, 64 KiB header + Tekken tokenizer) and `tail.bin` (`[exp_end, total_bytes)`, `21.2 GiB` `experts.layout + gguf + meta`) locally with SHA-256 verification, exposes a sparse-VA `mmap` overlay (`PROT_NONE` + `MAP_FIXED`), and streams the `206.4 GiB` `experts` section directly into VRAM + pinned host RAM via parallel HTTPS Range during `POST /v1/load`.
- **Default Host RAM KV (`--kv-resident host`):** `serve.sh` maps `basalt.kv_resident = "auto"` -> `"kv-resident": "host"` for `mistral5-flash` (SDSA host KV streaming with GPU CLOCK slot cache), keeping 96 GB VRAM focused on hot experts even at `256K–1M` context (`--kv-resident 0` switches back to VRAM KV).

---

## 2. Multi-Window Lazy Engram & `RowCache`

- **Lazy open (`BASALT_ENGRAM_LAZY_OPEN=1`):** During `POST /v1/load`, `PleReader` allocates the `4 GiB` `RowCache` immediately (so `expert_tier.cpp` reserves space for it) and defers `DirectFile::open()` + `mmap()` until Warmup, after punch-on-read finishes and `--finalize-engram` sizes RAM windows from real `MemAvailable`.
- **Sparse SSD boundary protection (`+4096 B`):** Because `IQ4_NL` (`144 B`) rows do not divide `4096 B`, sparse SSD downloads overlap interior window boundaries by 1 page (`+4 KiB`) so `O_DIRECT` reads straddling a boundary never hit punched zero blocks.
- **`O_DIRECT` + filtered `RowCache`:** Keeping `/content` on `O_DIRECT` avoids `23×` page-cache bloat and cgroup OOM pressure. `RowCache::insert()` skips SSD-resident Layer 14 4-gram ranges (`cache_skip`) so long prefills cannot evict hot 2/3-gram rows, while `BASALT_ENGRAM_INFLIGHT=256` raises `PleReader` queue depth from 64 to 256.

---

## 3. Basalt `v0.12.0` Unified Engine & Prebuilt Binary

- **Unified `sm_120` prebuilt fast path (`vm/build.sh`):** By default (`basalt.ref = ""`), `build.sh` downloads the single pinned unified `prebuilt-v0.12.0` tarball (`-DBASALT_MODELS=deepseek41,mistral5` + standalone `abliterate`) from [`manifest.json`](../basalt_colab/vm/manifest.json), verifies `prebuilt_sha256` and all required patch symbols, enforces exact `uv.lock` Python package version parity into `/mnt/ram/pydeps` (matching Basalt `serve/doctor.py` without modifying Colab's system Python), and finishes in **~10s** in parallel with model staging. Passing `--basalt-ref <ref>` or encountering a mismatch transparently falls back to cloning and compiling from source.
- **Native `v0.11.0`–`v0.12.0` features (`vm/serve.sh` & `vm/boot.sh`):** Unified `deepseek41` + `mistral5` binary (with `in_engine_vision = True` for both models), Mistral 5 Flash SDSA Host RAM KV streaming (`--kv-resident host`), `FileCache::BypassOnLinux` POSIX `DirectFile` split (`direct_file_posix.cpp`), `tiers_.ple_row_cache` reservation & `read_usable()` host memory accounting, uncapped page-locked RAM expert residency, `io_uring` `DirectFile`, `POST /v1/cache/clear`, OpenAPI `/openapi.json`/`/docs`/`/redoc`, elastic FP8/FP16/INT8 KV up to `1M`, Dynamic Vision (`0 MiB` idle VRAM/RAM), and `32 GiB` disk conversation cache (`$SSD_DIR/conv_cache`).
- **Colab G4 patches ([`patch_basalt.py`](../basalt_colab/vm/patch_basalt.py)):** Adapted for Basalt `v0.12.0+` (`src/models/deepseek41/model.cpp`, `src/platform/direct_file_posix.cpp`, `src/core/expert_tier.cpp`, `src/core/loader.cpp`, `serve/service_load.py`, `src/ngram/ple_reader.cpp`, `src/core/ram_load.cpp`) covering `BASALT_ENGRAM_*` env wiring, legacy split `DirectFile` with `std::atomic<uint64_t>` size, tmpfs punch-credit in `read_usable()`, two-wave punch-on-read + fail-fast `homes_.file > 0` guard, multi-window lazy `mmap()` + `RowCache` skip filter (`signal_done()`), and parallel `cudaHostRegister` (`pin_ram_spans`, shared by both DeepSeek-V4.1 and Mistral 5).
- **In-place abliteration ([`abliterate_basalt.py`](../basalt_colab/vm/abliterate_basalt.py) + [`abliterate.c`](../basalt_colab/vm/abliterate.c)):** Single standalone OpenMP C binary (`-DABLITERATE_STANDALONE`, zero `libggml` dependency) handling both models in place (~2–4s, 0% decode overhead):
  - **DeepSeek-V4.1-Flash:** mrfakename rank-2 43 KB edit (`1214`: 80/80 `Q8_0`/`Q5_K`/`Q6_K` tensors, KL `0.052`; `1017`: 62/62 tensors, KL `0.067`) using fixed-scale stochastic rounding.
  - **Mistral 5 Flash:** mrfakename rank-1 25 KB edit (`mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated`, refusals `99→6` chat / `99→5` think, KL `0.015`) mapped from `blocks`/`kinds` via `mistral5.layer_pattern` onto all 64/64 residual-write tensors (`gdp_out`, `attn_out`, `ffn_down`, `shexp_down` in Basalt `block_mxfp8` with dynamic UE8M0 scales + OCP E4M3 unbiased stochastic rounding; `moe_lat_up` in native `BF16` RNE), directly editing `tail.bin` (with `--header-file`/`--data-file`/`--data-base-offset`) or full `nvme-direct` packs with crash-safe warm-restart state tracking.

---

## 4. Allocation Strategy & Six-Layer Cost Protection

- **MCP-first allocation + native `colab` CLI takeover ([`mcp.py`](../basalt_colab/mcp.py)):** Under default `colab.alloc_backend = "auto"`, `basalt-colab` calls Colab Remote MCP (`https://colaboratory.googleapis.com/mcp`, pure stdlib JSON-RPC 2.0) using OAuth2 tokens read through a cross-env stdin/stdout bridge to `google-colab-cli` (supporting isolated `uv tool` / `pipx` / `pyenv` Python environments with zero runtime deps). Once `create_runtime` provisions a G4, the bridge reconciles its `endpoint` against `list_assignments()`, writes `SessionState` into `google-colab-cli`'s store, and verifies `colab exec` takeover so upload, boot, SSH tunnel, and `stop` run natively via `colab`. `DEADLINE_EXCEEDED` preserves the same UUID4 `requestId` plus `list_runtimes` baseline-diff reconciliation; tunnel repair refreshes >60 min proxy tokens via `get_runtime`; teardown verifies zero leftover runtimes via both `colab stop` and MCP `delete_runtime`. If no GCP quota project is accessible, `auto` falls back cleanly to legacy `colab new`.

1. **`0.5s` `MSG_PEEK` disconnect cancel** (`proxy.py`) — aborts active GPU prefill/decode and cancels cold-start waits when a client hangs up.
2. **Orphan cold-start abort** (`orphan_boot_s = 30s`) — cancels VM boot if all waiting clients disconnect.
3. **Idle auto-stop** (`idle_min = 30m`, hot-reloadable) — stops G4 automatically when idle.
4. **Proxy hard cap** (`max_hours = 6h`, hot-reloadable) — enforces maximum session duration.
5. **Detached `_watchdog` process** — survives a `SIGKILL` of the local proxy (stops via `colab stop` + MCP `delete_runtime` fallback).
6. **VM-side hard-cap timer** (`boot.sh`) — kills Basalt and wipes `/content/secrets` if your laptop sleeps or loses network.

---

## 5. Local Development & Verification

```bash
ruff check basalt_colab
ruff check --no-respect-gitignore --select F,B,E9 basalt_colab tests basalt_colab/vm/*.py
mypy basalt_colab
bash -n basalt_colab/vm/*.sh
python3 -B -m unittest discover -s tests -v
```
