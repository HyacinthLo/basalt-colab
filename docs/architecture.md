# Architecture & Engineering

Technical design of `basalt-colab` on Google Colab G4 (RTX PRO 6000 Blackwell 96 GB VRAM, ~176 GiB usable host RAM, ~220 GiB `/content` disk). Runs a single unified `sm_120` binary built from our fork [`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) (`fork/mistral5-flash` @ `7c9e9c958`, based on upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.12.0`): `deepseek41` originates from upstream `v0.12.0`, while `mistral5` (Mistral 5 Flash 422B MXFP4 + `--kv-resident host`) is added by the fork.

---

## 1. Adaptive Storage & Staging Pipeline (`vm/boot.sh`)

Before planning storage, `boot.sh` runs a **Stage 0** probe over `/proc/mounts` for any writable local `ext4`/`xfs`/`btrfs` volume with `>= 120 GiB` free and `> 600 MiB/s` synced write speed (setting `SSD_DIR` and `CONV_CACHE_DIR`; falling back to `/content`).

### DeepSeek V4.1 Flash (`deepseek41`)

[`basalt_jobs.py`](../basalt_colab/vm/basalt_jobs.py) reads the remote 64 KiB `BASALTMF v2/v3` header (plus `meta` JSON for hybrid packs) via HTTP Range and picks a **zero-SSD-expert** staging plan:

1. **`ram+ram` (`stq-1.75` [1214 default], 129.3 GiB backbone + streaming `Q6_K→Q5_K` `125.9 GiB` Engram; and `ud-iq1_m` [1214 fast boot], 139.1 GiB backbone + 103.0 GiB `IQ4_NL` Engram):**
   - Streams the backbone into `/mnt/ram/model.basalt` via zero-dep C11 Keep-Alive fetcher [`pfetch_c.c`](../basalt_colab/vm/pfetch_c.c) (`dlopen("libcurl.so.4")`, `w=64, chunk=64M`, Python fallback via `pfetch.py`), shrinks it via punch-on-read during `POST /v1/load`, and overlaps `engram.bin` download with Wave 2 RAM weight loading as soon as Wave 1 (`cuda0`) punches `model.basalt` below `64 GiB` (zero-copy `mmap()`, `RowCache` disabled). **0 SSD I/O.**
   - For `150.21 GiB` `Q6_K` Engram packs whose backbone fits tmpfs (`stq-1.75` / custom 1214 STQ packs), [`basalt_jobs.py`](../basalt_colab/vm/basalt_jobs.py) patches `meta.engram` in-place (+ refreshes `meta` SHA-256) and `pfetch_c.c` transcodes directly in-process (shared math core [`engram_transcode_core.h`](../basalt_colab/vm/engram_transcode_core.h)): `Q4_K` (`103.0 GiB`, `~27 GiB` free RAM headroom) at default `1M × 4` or `>=512K` / multi-slot concurrency, and `Q5_K` (`125.89 GiB`, `cos=0.9993` / `28.4 dB`) at `262K × 1` (or `BASALT_ENGRAM_TRANSCODE=q5k`), eliminating Colab's `2,100 IOPS` cold-prefill bottleneck (`BASALT_ENGRAM_TRANSCODE=off` opts back into raw `Q6_K` `ram+hybrid`).
   - **Measured on Colab G4 (`1214 UD-IQ1_M`, [`jesdga/DeepSeek-V4.1-Flash-1214-Basalt`](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt)):** `88s` VM cold boot (`9s` prebuilt + `uv.lock` sync, `2s` 80/80 abliterate, `10.7s` load placing `80.6 GiB` VRAM [`2.4s`] + `51.3 GiB` pinned RAM [`7.9s`], `model.basalt` punched to `1.6 GiB`, `32s` Engram); `191.9 tok/s` sustained 512-tok codegen (`97.5%` VRAM hit, `0.6%` PCIe, `acc=72%`), `208.2 tok/s` parallel tool calls (`94.6%` VRAM hit, `0.85s`), `167.5 tok/s` `/v1/messages`, `178.6 tok/s` single & adjacent 2-image dynamic vision (`520 ms` / `474 ms` encode), single-channel Codex `/v1/responses` thinking verified, `0 ms` Engram overhead.
   - **Measured on Colab G4 (`1214 STQ-1.75` full-RAM `Q5_K`, [`florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt)):** **`100s` VM cold boot** (`11s` prebuilt, `41.3s @ 3,362 MB/s` avg / `3,714 MB/s` peak backbone [`4,242 MB/s` R1 peak], `5s` 80/80 `MXFP8` abliterate + meta, `9.5s` load placing `84.4 GiB` VRAM [`252/384` experts] + `37.5 GiB` pinned RAM [`132/384` experts], `model.basalt` punched to `2.2 GiB`, `43.1s @ 3,743 MB/s` avg / **`4,188 MB/s` peak** in-process `Q6_K→Q5_K` Engram overlapped with Wave 2 so only `39s` remains after `weights loaded`, `4.1 GiB` free RAM, `0` swap, `0` SSD). Versus raw `Q6_K` `ram+hybrid`, cut 13.2K cold prefill from `12.40s` (`25,815` SSD reads) to **`2.74s` (`4,829 tok/s`, `0 ms` Engram I/O, 4.53× faster)**, 3.4K cold prefill from `7.55s` to **`1.61s` (4.70× faster)**, and boosted decode by `+6.6%` to `+37.6%` across all 11 workloads (mean `160.6 tok/s`, short-run R1 `196.3 tok/s`).
2. **`ram+hybrid` (custom packs exceeding `ram+ram` budget or `BASALT_ENGRAM_TRANSCODE=off`):**
   - Streams the backbone to `/mnt/ram/model.basalt` while downloading the predicted sparse SSD Engram subset (`$SSD_DIR/engram_tail.bin`) **in parallel at `t = 2s`** (hidden behind backbone download & load).
   - After `POST /v1/load` + punch-on-read reclaims `/mnt/ram/model.basalt` to `~2 GiB`, `basalt_jobs.py --finalize-engram` reads real `/proc/meminfo` `MemAvailable` (preserving `>= 5 GiB` safety reserve) and maps compact `/mnt/ram/engram_*.bin` windows alongside `4 GiB` filtered `RowCache`.
3. **Fail-fast guard:** Packs whose backbone exceeds `VRAM + RAM` zero-SSD-expert capacity (e.g., `NVFP4`, ~294 GiB backbone) are rejected in ~1s before spending CU.

### Mistral 5 Flash (`mistral5`, 422B MXFP4 — [`artifact882/Mistral-5-Flash-Basalt`](https://huggingface.co/artifact882/Mistral-5-Flash-Basalt))

[`stage_flash.py`](../basalt_colab/vm/stage_flash.py) + [`basalt_vfile.c`](../basalt_colab/vm/basalt_vfile.c) adaptively stages the `227.62 GiB` `BASALTMF v2` pack without overflowing Colab G4's ~220 GiB `/content` disk or tmpfs:

- **`nvme-direct`** when a writable local volume has `>= pack_size + 12 GiB` free.
- **`ld_preload` (`libbasalt_vfile.so`)** on standard Colab G4: caches only tiny metadata spans (~27 MiB) locally with SHA-256 verification and downloads only the 64 abliterated tensors (`1.90 GiB` -> `/mnt/ram/stage_flash/ablit_tensors.bin`) via `pfetch_c` exposed through `OVERLAY <voff> <len> <foff> <path>` (binary-searched before `g_regions`, immediately reclaimed post-load via `fallocate -p` + `rm -f`). Both `experts` (`206.39 GiB`) and `gguf` (`21.20 GiB`) stream over a bounded sliding-window HTTP Range prefetcher (`PREFETCH 64 32 128`, `4.0 GiB` max ring, `BASALT_LOADER_STREAM_ORDER=1` ascending offset sort) with frontier tail hedging (`BASALT_VFILE_HEDGE_MS=2000`, max 4 concurrent, separate buffer to avoid racing the primary worker), 10s progress / `max_stall` telemetry, auto-`munmap` after idle, and safe multi-region preemption/resume (`initial_pass_done` is only set when `pass_complete` reaches >=85% served or >=75% + last block, preventing `vision`'s `3.16 GiB` `gguf` pre-read from disabling the subsequent `18 GiB` `gguf` load).
  - **Measured on Colab G4:** VM boot fell from **`920s` (15m 20s)** baseline (`77s` stage + `824.9s` load @ ~`260 MB/s`) to **`216s`** (R1, `64×32 MiB`, `experts` @ `3,234 MB/s` avg / `3,658 MB/s` peak) and **`172s` (2m 52s, 5.35× faster)** in R3 even during an `1,850 MB/s` CDN window (`6s` stage, `3s` overlay abliterate, `145.1s` load with `gguf` resuming in `14.5s @ 1,804 MB/s` vs `146s` un-prefetched in R2, `18–20 GiB` free RAM post-load, `0` swap, `923 MiB` free VRAM, `102.2–118.0 tok/s`). `--full-tail` preserves the legacy `21.2 GiB` local `tail.bin` mode.
- **Default Host RAM KV (`--kv-resident host`):** `serve.sh` maps `basalt.kv_resident = "auto"` -> `"kv-resident": "host"` for `mistral5` (SDSA host KV streaming with GPU CLOCK slot cache, implemented in the `HyacinthLo/basalt` `fork/mistral5-flash` branch), keeping 96 GB VRAM focused on hot experts even at `256K–1M` context (`--kv-resident 0` switches back to VRAM KV).

---

## 2. Multi-Window Lazy Engram & `RowCache`

- **Lazy open (`BASALT_ENGRAM_LAZY_OPEN=1`):** During `POST /v1/load`, `PleReader` allocates the `4 GiB` `RowCache` immediately (so `expert_tier.cpp` reserves space for it) and defers `DirectFile::open()` + `mmap()` until Warmup, after punch-on-read finishes and `--finalize-engram` sizes RAM windows from real `MemAvailable`.
- **Sparse SSD boundary protection (`+4096 B`):** Because `IQ4_NL` (`144 B`) rows do not divide `4096 B`, sparse SSD downloads overlap interior window boundaries by 1 page (`+4 KiB`) so `O_DIRECT` reads straddling a boundary never hit punched zero blocks.
- **`O_DIRECT` + filtered `RowCache`:** Keeping `/content` on `O_DIRECT` avoids `23×` page-cache bloat and cgroup OOM pressure. `RowCache::insert()` skips SSD-resident Layer 14 4-gram ranges (`cache_skip`) so long prefills cannot evict hot 2/3-gram rows, while `BASALT_ENGRAM_INFLIGHT=256` raises `PleReader` queue depth from 64 to 256.

---

## 3. Unified Fork Engine, Pinned Sources & Prebuilt Binary

- **Engine provenance & pinned sources ([`manifest.json`](../basalt_colab/vm/manifest.json)):**
  - **Upstream base:** [`jesdga95/basalt`](https://github.com/jesdga95/basalt) tag `v0.12.0` (`deepseek41`, `FileCache::BypassOnLinux`, `tiers_.ple_row_cache`, `io_uring` `DirectFile`, `POST /v1/cache/clear`, OpenAPI `/openapi.json`/`/docs`/`/redoc`, elastic FP8/FP16/INT8 KV up to `1M`, Dynamic Vision, and `32 GiB` disk `conv_cache`).
  - **Fork used for builds:** [`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) branch `fork/mistral5-flash` @ `7c9e9c9585a38920315cea5dbb75a4dfceb5a6ad` (adds **Mistral 5 Flash 422B** model support and SDSA `--kv-resident host`). **Mistral 5 Flash is not in upstream `jesdga95/basalt` `v0.12.0`.**
  - **Model weights:** `stq-1.75` from [`florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) (base [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)), `ud-iq1_m` from [`jesdga/DeepSeek-V4.1-Flash-1214-Basalt`](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), `mxfp4` from [`artifact882/Mistral-5-Flash-Basalt`](https://huggingface.co/artifact882/Mistral-5-Flash-Basalt) (base [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview), official HF repo for Mistral 5 Flash Preview).
  - **Abliteration edits:** `deepseek41` from [`mrfakename/DeepSeek-V4.1-Flash-1214-abliterated`](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated) (`3c7192a4`), `mistral5` from [`mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated`](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated) (`a15acae2`).
- **Unified `sm_120` prebuilt fast path (`vm/build.sh`):** By default (`basalt.ref = ""`), `build.sh` downloads the pinned [`prebuilt-v0.12.0`](https://github.com/HyacinthLo/basalt-colab/releases/tag/prebuilt-v0.12.0) tarball (`-DBASALT_MODELS=deepseek41,mistral5` + standalone `abliterate` + `abliterate.c.sha256`, built from `HyacinthLo/basalt` `fork/mistral5-flash` @ `7c9e9c958` + `patch_basalt.py`), verifies `prebuilt_sha256` and active patch symbols, enforces exact `uv.lock` Python package version parity into `/mnt/ram/pydeps` (matching Basalt `serve/doctor.py` without modifying Colab's system Python), and finishes in **~10s** in parallel with model staging. Passing `--basalt-ref <ref>` (or a checksum mismatch) clones and compiles from `manifest.json`'s `basalt_repo` (`HyacinthLo/basalt`).
- **Colab G4 patches ([`patch_basalt.py`](../basalt_colab/vm/patch_basalt.py)):** Surgical patches applied on top of `HyacinthLo/basalt` `fork/mistral5-flash` (also compatible with upstream `jesdga95/basalt` `v0.12.0` for `deepseek41`: `src/models/deepseek41/model.cpp`, `src/core/expert_tier.cpp`, `src/core/loader.cpp`, `serve/service_load.py`, `src/ngram/ple_reader.cpp`, `src/core/ram_load.cpp`) covering `BASALT_ENGRAM_*` env wiring, tmpfs punch-credit in `read_usable()`, two-wave punch-on-read + fail-fast `homes_.file > 0` guard, `BASALT_LOADER_STREAM_ORDER=1` ascending offset sorting when streaming without punch-on-read, multi-window lazy `mmap()` + `RowCache` skip filter, and parallel `cudaHostRegister` (`pin_ram_spans`, shared by both DeepSeek V4.1 and Mistral 5).
- **In-place abliteration ([`abliterate_basalt.py`](../basalt_colab/vm/abliterate_basalt.py) + [`abliterate.c`](../basalt_colab/vm/abliterate.c)):** Single standalone OpenMP C binary (zero `libggml` dependency) handling both models in place (~3–5s, 0% decode overhead):
  - **DeepSeek V4.1 Flash:** [`mrfakename/DeepSeek-V4.1-Flash-1214-abliterated`](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated) rank-2 `43 KB` edit (`80/80` `MXFP8`/`Q8_0`/`Q5_K`/`Q6_K` tensors, KL `0.052`) using unbiased stochastic rounding.
  - **Mistral 5 Flash:** [`mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated`](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated) rank-1 `25 KB` edit (refusals `99→6` chat / `99→5` think, KL `0.015`) mapped from `blocks`/`kinds` via `mistral5.layer_pattern` onto all 64/64 residual-write tensors (`gdp_out`, `attn_out`, `ffn_down`, `shexp_down` in Basalt `block_mxfp8` with dynamic UE8M0 scales + OCP E4M3 unbiased stochastic rounding; `moe_lat_up` in native `BF16` RNE), directly editing the compact `1.90 GiB` RAM overlay (via `--meta-file`/`--meta-base-offset`/`--overlay-manifest`), legacy `tail.bin`, or full `nvme-direct` packs with crash-safe warm-restart state tracking.

---

## 4. Allocation Strategy & Six-Layer Cost Protection

- **MCP-first allocation + pure-local CLI bridge ([`mcp.py`](../basalt_colab/mcp.py) & [`allocator.py`](../basalt_colab/allocator.py)):** Under default `colab.alloc_backend = "auto"`, `basalt-colab` calls Colab Remote MCP (`https://colaboratory.googleapis.com/mcp`, pure stdlib JSON-RPC 2.0). `ColabCliBridge` performs **zero network I/O inside the isolated `google-colab-cli` subprocess** (`read_oauth_json` / `write_oauth_json` / pure-local `register_session` with `COLAB_CLI_REQUEST_TIMEOUT=15` as a safety net), eliminating unbounded `requests` hangs behind subprocess timeouts. OAuth2 token refresh (`refresh_oauth_token_http`, cached in memory at `0.04ms`/hit with grace-period retention) and optional XSSI-safe endpoint reconciliation (`reconcile_runtime_endpoint`, non-fatal fallback to `rt_id`) run in the parent process via stdlib `urllib.request` with strict timeouts and retries. `handover_mcp_runtime()` records `allocated_ts` immediately before registration so billing never includes queue wait time, and `alloc_via_mcp()` absorbs up to 3 transient bridge errors before falling back to `colab new` (in `auto` mode). `DEADLINE_EXCEEDED` preserves the same UUID4 `requestId` plus `list_runtimes` baseline-diff reconciliation; tunnel repair refreshes >60 min proxy tokens via `get_runtime`; teardown verifies zero leftover runtimes via both `colab stop` and MCP `delete_runtime` (bypassing a dead `control_proxy` on both client and bridge).

1. **`0.5s` `MSG_PEEK` disconnect cancel** (`proxy.py`) — aborts active GPU prefill/decode and cancels cold-start waits when a client hangs up.
2. **Orphan cold-start abort** (`orphan_boot_s = 30s`) — cancels VM boot if all waiting clients disconnect.
3. **Idle auto-stop** (`idle_min = 30m`, hot-reloadable) — stops G4 automatically when idle.
4. **Proxy hard cap** (`max_hours = 6h`, hot-reloadable) — enforces maximum session duration.
5. **Detached `_watchdog` process** (`allocator.py`) — survives a `SIGKILL` of the local proxy (stops via `colab stop` + MCP `delete_runtime` fallback).
6. **VM-side hard-cap timer** (`boot.sh`) — kills Basalt and wipes `/content/secrets` if your laptop sleeps or loses network.

---

## 5. Local Development & Verification

```bash
ruff check basalt_colab tests
mypy basalt_colab
bash -n basalt_colab/vm/*.sh
shellcheck -S warning basalt_colab/vm/*.sh
python3 -B -m unittest discover -s tests -v
```
