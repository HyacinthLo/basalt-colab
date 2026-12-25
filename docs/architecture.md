# Architecture & Engineering

Technical design of `basalt-colab` on Google Colab G4 (RTX PRO 6000 Blackwell 96 GB VRAM, ~176 GiB usable host RAM, ~220 GiB `/content` disk) with **Basalt v0.10.0**.

---

## 1. Adaptive Storage & Staging Pipeline (`vm/boot.sh`)

Before planning storage, `boot.sh` runs a **Stage 0** probe over `/proc/mounts` for any writable local `ext4`/`xfs`/`btrfs` volume with `>= 120 GiB` free and `> 600 MiB/s` synced write speed (setting `SSD_DIR` and `CONV_CACHE_DIR`; falling back to `/content`).

Next, [`basalt_jobs.py`](../basalt_colab/vm/basalt_jobs.py) reads the remote 64 KiB `BASALTMF v2/v3` header (plus `meta` JSON for hybrid packs) via HTTP Range and picks a **zero-SSD-expert** staging plan:

1. **`ram+ram` (`ud-iq1_m` [1214 default] / `1017-ud-iq1_m`, 139.1 GiB backbone + 103.0 GiB `IQ4_NL` Engram):**
   - Streams the backbone into `/mnt/ram/model.basalt` (~3.5–4.1 GiB/s via `pfetch.py`), shrinks it to `1.6 GiB` via punch-on-read during `POST /v1/load`, then streams 100% of Engram into `/mnt/ram/engram.bin` (zero-copy `mmap()`, `RowCache` disabled). **0 SSD I/O.**
   - **Measured on Colab G4 (`Basalt v0.10.0` + `1214 UD-IQ1_M`):** `88s` VM cold boot (`9s` prebuilt + `uv.lock` sync, `2s` 80/80 abliterate, `10.7s` load placing `80.6 GiB` VRAM [`2.4s`] + `51.3 GiB` pinned RAM [`7.9s`], `model.basalt` punched to `1.6 GiB`, `32s` Engram); `191.9 tok/s` sustained 512-tok codegen (`97.5%` VRAM hit, `0.6%` PCIe, `acc=72%`), `208.2 tok/s` parallel tool calls (`94.6%` VRAM hit, `0.85s`), `167.5 tok/s` `/v1/messages`, `178.6 tok/s` single & adjacent 2-image dynamic vision (`520 ms` / `474 ms` encode), single-channel Codex `/v1/responses` thinking verified, `0 ms` Engram overhead.
2. **`ram+hybrid` (`ud-iq2_xxs` [1017], 162.85 GiB backbone + 103.0 GiB `IQ4_NL` Engram):**
   - Streams the backbone to `/mnt/ram/model.basalt` while downloading the predicted sparse SSD Engram subset (`$SSD_DIR/engram_tail.bin`) **in parallel at `t = 2s`** (hidden behind backbone download & load).
   - After `POST /v1/load` + punch-on-read reclaims `/mnt/ram/model.basalt` to `1.6 GiB`, `basalt_jobs.py --finalize-engram` reads real `/proc/meminfo` `MemAvailable` (preserving `>= 5 GiB` safety reserve) and maps compact `/mnt/ram/engram_*.bin` windows.
   - **Measured on Colab G4 (`Basalt v0.6.1`):** `211/384` VRAM expert tier (`179` beside prompt workspaces) + pinned RAM homes (`0` on SSD, `4,366 MiB` free VRAM post-load, `1,256 MiB` free after 9.4K prefill); `80.12 GiB` in 2 RAM windows (100% of Layer 1 + Layer 14 3/4-gram) + `22.88 GiB` Layer 14 2-gram on sparse SSD + `4 GiB` `RowCache` (`4.3 GiB` available RAM; `94.5–95.4%` decode VRAM hit; `1.3–1.9%` PCIe; `2,045.2 tok/s` 9.4K prefill with `wait=0, dequant=0, host=0`).
3. **Fail-fast guard:** Packs whose backbone exceeds `VRAM + RAM` zero-SSD-expert capacity (e.g., `NVFP4`, ~294 GiB backbone) are rejected in ~1s before spending CU.

---

## 2. Multi-Window Lazy Engram & `RowCache`

- **Lazy open (`BASALT_ENGRAM_LAZY_OPEN=1`):** During `POST /v1/load`, `PleReader` allocates the `4 GiB` `RowCache` immediately (so `expert_tier.cpp` reserves space for it) and defers `DirectFile::open()` + `mmap()` until Warmup, after punch-on-read finishes and `--finalize-engram` sizes RAM windows from real `MemAvailable`.
- **Sparse SSD boundary protection (`+4096 B`):** Because `IQ4_NL` (`144 B`) rows do not divide `4096 B`, sparse SSD downloads overlap interior window boundaries by 1 page (`+4 KiB`) so `O_DIRECT` reads straddling a boundary never hit punched zero blocks.
- **`O_DIRECT` + filtered `RowCache`:** Keeping `/content` on `O_DIRECT` avoids `23×` page-cache bloat and cgroup OOM pressure. `RowCache::insert()` skips SSD-resident Layer 14 4-gram ranges (`cache_skip`) so long prefills cannot evict hot 2/3-gram rows, while `BASALT_ENGRAM_INFLIGHT=256` raises `PleReader` queue depth from 64 to 256.

---

## 3. Basalt `v0.10.0` Integration & Prebuilt Binary

- **Prebuilt `sm_120` fast path (`vm/build.sh`):** By default (`basalt.ref = ""`), `build.sh` downloads the pinned `prebuilt-v0.10.0` tarball from [`manifest.json`](../basalt_colab/vm/manifest.json), verifies `prebuilt_sha256` and all required patch symbols, enforces exact `uv.lock` Python package version parity into `/mnt/ram/pydeps` (matching Basalt `v0.8.0+`'s `serve/doctor.py` startup check without modifying Colab's system Python; falls back to `pyproject.toml`/`requirements.txt` for older `--basalt-ref` checkouts), and finishes in **~10s** in parallel with the backbone download (skipping the ~9 min CUDA compile). Passing `--basalt-ref <ref>` or encountering a mismatch transparently falls back to cloning and building from source.
- **Native `v0.9.0`–`v0.10.0` features (`vm/serve.sh` & `vm/boot.sh`):** Uncapped page-locked RAM expert residency on native Linux (`#2813`), Linux `io_uring` `DirectFile` & on-demand 8-way LRU `RowCache` (`#2704`), DeepSeek-V4.1-Flash MXFP8/MXFP4/BF16 kernel speedups (32-warp/wave-fit MXFP8 dispatch with L2 prefetch, paired MXFP8 shared gate/up, grouped MXFP8 `attn_out`, overlapped Layer-1 Engram lookup, pre-warmed prompt kernels, `#2836` CUDA graph capture fix), faster AVX/IQ1/Q8_K CPU kernels & L3-balanced expert pool, O(1) streaming DeepSeek pre-tokenizer & linear trackers, >131K streaming conversation resume + compaction/tool-call checkpoint retention, single-channel Responses reasoning stream (fixing Codex duplicate thinking), Anthropic `/v1/messages` overflow compact wording, two-adjacent-image support, DSML edge-case fixes, plus `v0.8.0`'s `POST /v1/cache/clear`, OpenAPI `/openapi.json`/`/docs`/`/redoc`, `basalt config check`, elastic FP8/FP16 KV up to 1M, Dynamic Vision (`0 MiB` idle VRAM/RAM), and `32 GiB` disk conversation cache (`$SSD_DIR/conv_cache`).
- **7 surgical patches ([`patch_basalt.py`](../basalt_colab/vm/patch_basalt.py)):** `O_DIRECT` tmpfs fallback (`#835`) and `alloc_ram` THP (`#834`) were upstreamed in `v0.6.0`; the remaining patches cover `BASALT_ENGRAM_*` env wiring (`model.cpp` `e.path`), `DirectFile` legacy split support (preserving native Linux `io_uring` for standard/hybrid Engram while guarding legacy `fd2` fallback), multi-window `mmap()` + lazy open + `RowCache` skip filter (adapted for `v0.9.0+` on-demand LRU `RowCache` & `signal_done()`), two-wave punch-on-read + fail-fast `homes_.file > 0` guard + `serve/service_load.py` punch guard, and parallel `cudaHostRegister`.
- **In-place abliteration ([`abliterate_basalt.py`](../basalt_colab/vm/abliterate_basalt.py) + [`abliterate.c`](../basalt_colab/vm/abliterate.c)):** Automatically selects mrfakename's checkpoint-matched 43 KB rank-2 edit (`1214`: 80/80 target `Q8_0`/`Q5_K`/`Q6_K` tensors, `s = 1.6`, KL `0.052`; `1017`: 62/62 tensors, KL `0.067`) and applies it in place in ~2–3s via OpenMP C with stochastic rounding (0% decode penalty, `BASALTMF v2/v3` compatible).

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
