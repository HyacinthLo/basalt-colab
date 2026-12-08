# Architecture & Engineering

Technical design of `basalt-colab` on Google Colab G4 (RTX PRO 6000 Blackwell 96 GB VRAM, ~176 GiB usable host RAM, ~220 GiB `/content` disk) with **Basalt v0.7.1**.

---

## 1. Adaptive Storage & Staging Pipeline (`vm/boot.sh`)

Before planning storage, `boot.sh` runs a **Stage 0** probe over `/proc/mounts` for any writable local `ext4`/`xfs`/`btrfs` volume with `>= 120 GiB` free and `> 600 MiB/s` synced write speed (setting `SSD_DIR` and `CONV_CACHE_DIR`; falling back to `/content`).

Next, [`basalt_jobs.py`](../basalt_colab/vm/basalt_jobs.py) reads the remote 64 KiB `BASALTMF v2` header (plus `meta` JSON for hybrid packs) via HTTP Range and picks a **zero-SSD-expert** staging plan:

1. **`ram+ram` (`ud-iq1_m`, 139.1 GiB backbone + 103.0 GiB `IQ4_NL` Engram):**
   Streams the backbone into `/mnt/ram/model.basalt` (~3.45 GB/s via `pfetch.py`), shrinks it to `~1.6 GiB` via punch-on-read during `POST /v1/load`, then streams 100% of Engram into `/mnt/ram/engram.bin` (zero-copy `mmap()`, `RowCache` disabled). **0 SSD I/O.**
2. **`ram+hybrid` (`ud-iq2_xxs`, 162.85 GiB backbone + 103.0 GiB `IQ4_NL` Engram):**
   - Streams the backbone to `/mnt/ram/model.basalt` while downloading the predicted sparse SSD Engram subset (`$SSD_DIR/engram_tail.bin`) **in parallel at `t = 2s`** (hidden behind backbone download & load).
   - After `POST /v1/load` + punch-on-read reclaims `/mnt/ram/model.basalt` to `1.6 GiB`, `basalt_jobs.py --finalize-engram` reads real `/proc/meminfo` `MemAvailable` (preserving `>= 5 GiB` safety reserve) and maps compact `/mnt/ram/engram_*.bin` windows.
   - **Measured on Colab G4 (`Basalt v0.6.1`):** `211/384` VRAM expert tier (`179` beside prompt workspaces) + pinned RAM homes (`0` on SSD, `4,366 MiB` free VRAM post-load, `1,256 MiB` free after 9.4K prefill); `80.12 GiB` in 2 RAM windows (100% of Layer 1 + Layer 14 3/4-gram) + `22.88 GiB` Layer 14 2-gram on sparse SSD + `4 GiB` `RowCache` (`4.3 GiB` available RAM; `94.5–95.4%` decode VRAM hit; `1.3–1.9%` PCIe; `2,045.2 tok/s` 9.4K prefill with `wait=0, dequant=0, host=0`).
3. **`wave+hybrid` (`ud-q2_k_xl`, ~194.3 GiB backbone + 125.89 GiB `Q5_K` Engram — Stage 1 Micro-Wave):**
   - Avoids writing the 194 GiB backbone to slow `/content` (`~288 MiB/s`), writing **0 bytes of backbone to SSD** while launching the sparse SSD Engram tail (`~83.9 GiB`) in parallel at `t = 2s`.
   - Pre-fetches only the non-expert base sections (`header + meta + gguf + dspark + vision`, ~8–10 GiB) into sparse `/mnt/ram/model.basalt` and applies 62/62 in-place abliteration.
   - During `POST /v1/load`, `BASALT_WAVE_FETCH_CMD` ([`wave_fetch.sh`](../basalt_colab/vm/wave_fetch.sh) + zero-fork `pfetch.py --keepalive` with `os.pwrite`) streams only `[experts_lo, experts_hi)` (never overwriting abliterated dense weights): **Wave 1** loads VRAM experts and punches tmpfs; **Wave 2** sorts RAM experts by ascending offset and streams ~20 GiB micro-waves (`fetch → load → punch`, peak RAM `<= 141 GiB`).
   - Locks Layer 1 3/4-gram (`~42 GiB`) into a RAM window via `--finalize-engram` (protecting Layer 1, which has only Layer 0 ahead of `collect()`).
4. **Fail-fast guard:** Packs whose backbone exceeds `VRAM + RAM` zero-SSD-expert capacity (e.g., `NVFP4`, ~294 GiB backbone) are rejected in ~1s before spending CU.

---

## 2. Multi-Window Lazy Engram & `RowCache`

- **Lazy open (`BASALT_ENGRAM_LAZY_OPEN=1`):** During `POST /v1/load`, `PleReader` allocates the `4 GiB` `RowCache` immediately (so `expert_tier.cpp` reserves space for it) and defers `DirectFile::open()` + `mmap()` until Warmup, after punch-on-read finishes and `--finalize-engram` sizes RAM windows from real `MemAvailable`.
- **Sparse SSD boundary protection (`+4096 B`):** Because `IQ4_NL` (`144 B`) and `Q5_K` (`176 B`) rows do not divide `4096 B`, sparse SSD downloads overlap interior window boundaries by 1 page (`+4 KiB`) so `O_DIRECT` reads straddling a boundary never hit punched zero blocks.
- **`O_DIRECT` + filtered `RowCache`:** Keeping `/content` on `O_DIRECT` avoids `23×` page-cache bloat and cgroup OOM pressure. `RowCache::insert()` skips SSD-resident Layer 14 4-gram ranges (`cache_skip`) so long prefills cannot evict hot 2/3-gram rows, while `BASALT_ENGRAM_INFLIGHT=256` raises `PleReader` queue depth from 64 to 256.

---

## 3. Basalt `v0.7.1` Integration & Prebuilt Binary

- **Prebuilt `sm_120` fast path (`vm/build.sh`):** By default (`basalt.ref = ""`), `build.sh` downloads the pinned `prebuilt-v0.7.1` tarball from [`manifest.json`](../basalt_colab/vm/manifest.json), verifies `prebuilt_sha256` and all required patch symbols, and finishes in **6–14s** (skipping the ~9 min CUDA compile). Passing `--basalt-ref <ref>` or encountering a mismatch transparently falls back to cloning and building from source.
- **Native `v0.7.1` features (`vm/serve.sh` & `vm/boot.sh`):** Elastic shared KV pool slots up to 64 via optional `max-running` (`#1286`, replacing removed `parallel`), instant async server startup (`#1243`, awaited cleanly by `POST /v1/load`), faster DeepSeek-V4.1-Flash long-prompt prefill (`#1190`), tensor-core indexer scoring with Level2 tile skip, lossless DSpark drawn-draft sampling, batched `--route-prior` / `--route-tail-skip` (`#1251`), grammar-aware draft pruning, DeepSeek-V4.1-Flash vision (`#1528`), mixed tool-call (`#1487`) & idle KV-cell leak (`#1572`) fixes, `GET /v1/models/{id}` (`#1255`), `POST /apply-template` (`#701`), elastic FP8/FP16 KV up to 1M per slot, Dynamic Vision (`0 MiB` idle VRAM/RAM), and `32 GiB` disk conversation cache (`$SSD_DIR/conv_cache`, `0.5 ms` restore).
- **7 surgical patches ([`patch_basalt.py`](../basalt_colab/vm/patch_basalt.py)):** `O_DIRECT` tmpfs fallback (`#835`) and `alloc_ram` THP (`#834`) were upstreamed in `v0.6.0`; the remaining patches cover `BASALT_ENGRAM_*` env wiring, split/multi-window `mmap()` + lazy open + `RowCache` filter, punch-on-read + fail-fast `homes_.file > 0` guard + Stage 1 `BASALT_COLAB_WAVE_FETCH`, and parallel `cudaHostRegister`.
- **In-place abliteration ([`abliterate_basalt.py`](../basalt_colab/vm/abliterate_basalt.py) + [`abliterate.c`](../basalt_colab/vm/abliterate.c)):** Applies mrfakename's 43 KB rank-2 edit across all 62/62 target `Q8_0`/`Q5_K`/`Q6_K` tensors in ~3s via OpenMP C with stochastic rounding (0% decode penalty).

---

## 4. Six-Layer Cost Protection

1. **`0.5s` `MSG_PEEK` disconnect cancel** (`proxy.py`) — aborts active GPU prefill/decode and cancels cold-start waits when a client hangs up.
2. **Orphan cold-start abort** (`orphan_boot_s = 30s`) — cancels VM boot if all waiting clients disconnect.
3. **Idle auto-stop** (`idle_min = 30m`, hot-reloadable) — stops G4 automatically when idle.
4. **Proxy hard cap** (`max_hours = 6h`, hot-reloadable) — enforces maximum session duration.
5. **Detached `_watchdog` process** — survives a `SIGKILL` of the local proxy.
6. **VM-side hard-cap timer** (`boot.sh`) — kills Basalt and wipes `/content/secrets` if your laptop sleeps or loses network.

---

## 5. Local Development & Verification

```bash
ruff check basalt_colab
ruff check --no-respect-gitignore --select F,B,E9 basalt_colab tests scripts basalt_colab/vm/*.py
mypy basalt_colab
bash -n basalt_colab/vm/*.sh
python3 -B -m unittest discover -s tests -v
```
