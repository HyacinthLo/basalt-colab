<div align="center">

<h1>basalt-colab</h1>

<p><b>Run uncensored DeepSeek-V4.1-Flash on a single Google Colab G4 (Blackwell 96 GB), powered by <a href="https://github.com/jesdga95/basalt">Basalt v0.6.0</a>.</b><br>
100–193 tok/s lossless decode · up to 1M shared FP8 KV · 32 GiB Disk Conversation Cache · Dynamic Vision.<br>
Zero-dependency Python 3.11+ CLI · Unified Web Control Console · OpenAI &amp; Anthropic Gateway.</p>

<p>
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#quantization-tiers">Quant Tiers</a> ·
  <a href="#measured-performance">Benchmarks</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#console--coding-agents">Clients</a> ·
  <a href="#cost--safety">Cost &amp; Safety</a> ·
  <a href="#documentation">Docs</a>
</p>

<p>
  <a href="https://github.com/HyacinthLo/basalt-colab/actions/workflows/test.yml"><img src="https://github.com/HyacinthLo/basalt-colab/actions/workflows/test.yml/badge.svg" alt="Test Suite"></a>
  <a href="https://github.com/HyacinthLo/basalt-colab/releases/tag/prebuilt-v0.6.0"><img src="https://img.shields.io/badge/Basalt-v0.6.0%20sm__120-2ea043" alt="Basalt v0.6.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B%20%28zero%20deps%29-3776ab" alt="Python 3.11+ zero deps">
  <img src="https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-58a6ff" alt="Linux macOS Windows">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6e7681" alt="MIT License"></a>
</p>

<p><sub><b>English</b> · <a href="docs/README.zh-CN.md">简体中文</a></sub></p>

</div>

---

## Quick Start

**Requirements:** Python **3.11+**, an OpenSSH client (`ssh`, `ssh-keygen`), and a **Google AI Pro** (200 CU/month) or **Colab Pro** (100 CU/month) subscription. Zero third-party Python dependencies; CI-verified on **Linux, macOS, and Windows 10/11** (including WSL2, Docker/Remote SSH, and Termux).

```bash
# Install globally with uv (recommended)
uv tool install git+https://github.com/HyacinthLo/basalt-colab.git

# Or clone & install editable
git clone https://github.com/HyacinthLo/basalt-colab.git && cd basalt-colab
pip install --no-deps --no-build-isolation -e .
```

Start your Colab G4 endpoint (first run automatically installs `google-colab-cli==0.8.0` and walks through Google OAuth):

```bash
basalt-colab up                    # default UD-IQ1_M (~95–108s boot, 150–190+ tok/s)
basalt-colab up --quant ud-iq2_xxs # higher-quality 2-bit tier (157s boot, 100–161 tok/s)
basalt-colab console               # open http://127.0.0.1:18080/_console (no GPU woken)
basalt-colab connect dsh           # copy-ready config for DeepSeek Harness / Claude / Codex / OpenCode
```

<details>
<summary><b>Sample live boot output (Colab G4 · Basalt v0.6.0 · UD-IQ2_XXS)</b></summary>

```text
basalt-colab 0.3.0 · DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS (Basalt v0.6.0)

Starting a Colab G4 GPU · ~1.5-2 minutes (prebuilt binary)

   0:01  ✓  storage layout planned        (ram+hybrid · 0 experts on SSD)
   0:05  ✓  abliteration edit downloaded  (43 KB)
   0:14  ✓  Basalt prebuilt-v0.6.0 ready  (SHA-256 verified, 0s compile)
   1:20  ✓  Engram SSD tail downloaded    (22.75 GiB sparse, parallel)
   1:30  ✓  model backbone downloaded     (162.85 GiB -> /mnt/ram)
   1:33  ✓  abliteration baked into weights (62/62)
   1:53  ✓  model loaded onto GPU + RAM   (14.6s · 179+32 VRAM + 205 RAM)
   1:54  ✓  backbone punched & reclaimed  (model.basalt -> 1.6 GiB)
   1:54  ✓  Engram RAM windows sized      (80.25 GiB in 2 win · extra=0.00 GiB)
   2:36  ✓  Engram table loaded
   2:36  ✓  warmup answer done

✓ Ready after 2:37

  Console    http://127.0.0.1:18080/_console
  Web UI     http://127.0.0.1:18080/
  Base URL   http://127.0.0.1:18080/v1
  API key    sk-ds41-...
  Model      DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS (effort high, uncensored)
  Engine     UD-IQ2_XXS · 262K×2 FP8 KV · vision dynamic · route exact · ~141 tok/s

  Try it     basalt-colab ask "Hello!"
  Console    basalt-colab console
  Agents     basalt-colab connect [dsh|claude|codex|opencode|openai]
  Shell env  eval "$(basalt-colab env)"
  Stop       basalt-colab down

  About 9 compute units/hr · stops after 30 min idle
```

</details>

---

## Quantization Tiers

`basalt-colab` probes for fast local NVMe scratch (`>600 MiB/s`, fallback `/content`), reads the remote 64 KiB `.basalt` header, and automatically plans memory so **0 routed experts ever spill to SSD**:

| Quant (`--quant`) | Pack Size | Storage Mode on G4 | Quality vs BF16 | Speed (Lossless `exact`) | Status |
| --- | :---: | --- | --- | --- | --- |
| **`ud-iq1_m`** *(default)* | 260 GB | **`ram+ram`** (100% RAM+VRAM, 0 SSD I/O) | KLD `0.2779` · Top-1 `83.88%` | **148–193.8 tok/s** | Official HF pack |
| **`ud-iq2_xxs`** | 285 GB | **`ram+hybrid`** (`179` VRAM homes + `32` dynamic VRAM ext + `205` RAM homes = `384/384` unique; **`80.25 GiB` 2-window RAM Engram** + `22.75 GiB` sparse SSD + `4 GiB` `RowCache`) | KLD `0.2408` (**-13.4%**) · Top-1 `85.15%` | **100–141 tok/s** (**161.4** code) | Official HF pack · G4 verified |
| **`ud-q2_k_xl`** | 344 GB | **`wave+hybrid`** (Stage 1 Micro-Wave: **0 B backbone on SSD**, ~20 GiB chunks → punch; Layer 1 3/4-gram RAM window + filtered `RowCache`) | KLD `0.1501` (**-46.0%**) · Top-1 `88.42%` | **100–210 tok/s** *(upstream ref)* | Ready via `--pack-url` ([converter](scripts/build_q2k_xl_pack.py)) |
| `NVFP4` | 428 GB | **Rejected fail-fast** (0 CU wasted) | — | — | Backbone (`~294 GiB`) > G4 RAM+VRAM |

<details>
<summary><b>Which quantization tier should I pick?</b></summary>

- **`ud-iq1_m`** *(default)*: Fastest cold start (`~95–108s`), zero SSD I/O, highest throughput (`148–193.8 tok/s`). Ideal for rapid iteration and multi-stream agent workflows.
- **`ud-iq2_xxs`**: Noticeably lower KL divergence (`-13.4%`) while staying **100–141 tok/s** (peaking at **161.4 tok/s** on code) on Basalt `v0.6.0` with 100% of Layer 1 + Layer 14 3/4-gram Engram resident in RAM.
- **`ud-q2_k_xl`**: Near-BF16 quality (`KLD 0.1501`, PPL `2.7356` vs BF16 `2.7314`), natively supported by Basalt `v0.6.0` (`#481`) and Stage 1 `wave+hybrid`. Build your own pack from Unsloth GGUFs with [`scripts/build_q2k_xl_pack.py`](scripts/build_q2k_xl_pack.py) and pass `--quant ud-q2_k_xl --pack-url "..."` until an official HF `.basalt` pack is posted.

</details>

---

## Measured Performance

All numbers measured on a single Google Colab G4 (**RTX PRO 6000 Blackwell 96 GB**, 176.9 GiB RAM) with **100% lossless `exact` routing**, DSpark Q8_0 speculative draft, and 62/62 rank-2 abliteration active:

<p align="center">
  <img src="docs/assets/benchmarks.svg" width="900" alt="Measured decode throughput and quantization quality tradeoffs on Google Colab G4">
</p>

| Metric | `UD-IQ1_M` (`ram+ram`)<sup>1</sup> | `UD-IQ2_XXS` (`ram+hybrid`, `v0.6.0`) |
| --- | --- | --- |
| VM cold start (`prebuilt-v0.6.0` `sm_120`) | **~95–108s** (`build.sh` in 6–14s) | **157s** (`build.sh` 14s, `/load` 14.6s) |
| `/v1/chat/completions` (solo decode) | **148–160.4 tok/s** | **100–141.2 tok/s** (**161.4 tok/s** code phase) |
| `/v1/responses` (OpenAI Responses API) | **193.8 tok/s** | **114.8 tok/s** (`96.4%` hit, `0.9%` PCIe, `0.4s` TTFT) |
| `/v1/messages` (Anthropic Messages API) | **152.5 tok/s** | **100.4 tok/s** (`97.1%` hit, `0.6%` PCIe, `0.6s` TTFT) |
| 2-stream concurrent decode | **159.0 tok/s aggregate** (`78.7 + 80.3`) | Supported (`parallel = 2` native shared KV pool) |
| Context & KV cache | **Up to 1M per slot** (FP8: `0.24 GiB @ 262K`, `0.97 GiB @ 1M`; FP16 optional) | Same (`3,761 MiB` free VRAM with everything loaded) |
| Disk Conversation Cache | **32 GiB** (`/content/conv_cache`, `99.8%` KV restored in **0.5 ms**) | Same |
| Vision (`dynamic` mode) | **0 MiB idle VRAM / 0 MiB idle RAM**, ~1.0–1.6s on-demand encode | Same |
| Disconnect cancel (`MSG_PEEK`) | **0.48s** measured GPU decode abort after client hangup | Same |

<sub><sup>1</sup> `UD-IQ1_M` throughput baselines were measured on Colab G4 with Basalt `v0.5.7` (with `v0.6.0` `#802`/`#573` expected equal or faster); `UD-IQ2_XXS` numbers were measured end-to-end on Basalt `v0.6.0` (`prebuilt-v0.6.0`).</sub>

---

## How It Works

<p align="center">
  <img src="docs/assets/architecture.svg" width="900" alt="End-to-end architecture of basalt-colab connecting local coding agents through SSH to Basalt v0.6.0 on Colab G4">
</p>

- **Zero-SSD-expert staging:** Hot experts live in 96 GB Blackwell VRAM (`179` homes + `32` dynamic ext slots = `211/384` for `UD-IQ2_XXS`), the remaining complement lives in `MADV_HUGEPAGE` pinned host RAM (`205/384` homes; `384/384` unique routed experts), and punch-on-read (`FALLOC_FL_PUNCH_HOLE`) shrinks `/mnt/ram/model.basalt` down to **1.6 GiB** before streaming Engram.
- **Multi-window lazy Engram (`BASALT_ENGRAM_LAZY_OPEN=1`):** Hybrid tiers allocate the `4 GiB RowCache` (`INFLIGHT=256`) during `/load`, then measure real post-`/load` `MemAvailable` to map compact RAM windows (`80.25 GiB` covering 100% of Layer 1 + Layer 14 3/4-gram for `UD-IQ2_XXS`) alongside a `+4 KiB` boundary-protected sparse SSD file downloaded in parallel at `t = 2s`.
- **Stage 1 Micro-Wave (`wave+hybrid`):** For packs whose backbone exceeds tmpfs (`UD-Q2_K_XL`), `Loader::run()` streams only `[experts_lo, experts_hi)` on demand via zero-fork HTTP/1.1 Keep-Alive (`pfetch.py --keepalive`) in ~20 GiB ascending micro-waves (`fetch → load → punch`), keeping peak RAM ≤ 141 GiB and **0 bytes of backbone on SSD**.
- **In-place rank-2 abliteration:** mrfakename's 43 KB `abliteration-edit.npz` is baked into all 62/62 target `Q8_0`/`Q5_K`/`Q6_K` tensors in ~3s via standalone OpenMP C (`abliterate.c`, stochastic rounding, 0% decode slowdown, tunable `--uncensor-scale`).

Deep dive: [How It Works](docs/how-it-works.md) · [`UD-Q2_K_XL` Acceleration Blueprint](docs/q2k-xl-acceleration.md)

---

## Console & Coding Agents

**DeepSeek Harness (`dsh`) · Claude Code · Codex CLI · OpenCode · Cursor · OpenAI & Anthropic SDKs**

- **Unified Control Console (`basalt-colab console`)**: Opens `http://127.0.0.1:18080/_console` (auto-authenticated via `#key=` fragment, 0 CDN deps) to start/stop G4, copy live-synced client configs, hot-reload `config.toml`, watch real-time `tok/s` / VRAM hit %, and inspect 14-day CU billing curves.
- **Basalt Native Web UI (`http://127.0.0.1:18080/`)**: Proxies natively to Basalt's built-in chat and diagnostics UI once G4 is ready.
- **One-command client setup & shell env**:
  ```bash
  basalt-colab connect [dsh|claude|codex|opencode|openai]
  eval "$(basalt-colab env)"
  basalt-colab ask --image screenshot.png "Explain this error"
  ```

Full guide: [Control Console, Web UI & Coding Agents](docs/clients.md)

---

## Cost & Safety

Colab G4 bills **~8.9 compute units/hour** while running and **0 CU** when stopped:

| Subscription | Monthly Compute Units | Approximate G4 Hours |
| --- | :---: | :---: |
| **Google AI Pro** | 200 CU / month | ~22 hours |
| **Colab Pro** | 100 CU / month | ~11 hours |

**6 independent layers of cost protection:**
1. **`0.5s` `MSG_PEEK` disconnect cancel** — aborts active GPU prefill/decode and cancels cold-start waits on client hangup.
2. **Orphan cold-start abort** (`orphan_boot_s = 30s`) — stops booting if all waiting clients disconnect.
3. **Idle auto-stop** (`idle_min = 30m`, hot-reloadable live) — stops G4 automatically when idle.
4. **Proxy hard cap** (`max_hours = 6h`, hot-reloadable live) — enforces maximum session length.
5. **Detached `_watchdog` process** — survives a `SIGKILL` of the proxy process.
6. **VM-side hard-cap backstop** — kills Basalt and wipes `/content/secrets` even if your laptop sleeps or loses network.

---

## Documentation

- **Getting started:** [Setup & Dev Reference](SETUP.md) · [简体中文首页](docs/README.zh-CN.md)
- **Using it:** [Console, Web UI & Coding Agents](docs/clients.md) · [Configuration, Profiles & CLI Reference](docs/configuration.md) · [Troubleshooting & Operations](docs/troubleshooting.md)
- **Architecture:** [How It Works](docs/how-it-works.md) · [`UD-Q2_K_XL` Acceleration Blueprint](docs/q2k-xl-acceleration.md) · [Offline `UD-Q2_K_XL` Converter](scripts/build_q2k_xl_pack.py)
- **For AI coding agents:** [AGENT_START_HERE.md](AGENT_START_HERE.md)

---

## Credits & License

MIT License ([LICENSE](LICENSE)). Built on [Basalt](https://github.com/jesdga95/basalt) by jesdga95, DeepSeek-V4.1-Flash by DeepSeek, Unsloth's Dynamic V3.1 quantizations (`UD-IQ1_M` / `UD-IQ2_XXS` / `UD-Q2_K_XL`), mrfakename's 43 KB rank-2 `abliteration-edit.npz`, Google's `google-colab-cli`, and inspired by [leonxger/deepseek-colab](https://github.com/leonxger/deepseek-colab).
