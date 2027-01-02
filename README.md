<div align="center">

<h1>basalt-colab</h1>

<p>Run uncensored <b>DeepSeek V4.1 Flash</b> &amp; <b>Mistral 5 Flash (422B)</b> on a single Google Colab G4 (Blackwell 96 GB).<br>
Built on upstream <a href="https://github.com/jesdga95/basalt">Basalt</a> (<code>deepseek41</code>) and our fork <a href="https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash">HyacinthLo/basalt</a> (<code>fork/mistral5-flash</code> for <code>mistral5</code>).<br>
Local OpenAI &amp; Anthropic gateway · Unified Web Control Console · Zero-dependency Python 3.11+ CLI.</p>

<p>
  <a href="https://github.com/HyacinthLo/basalt-colab/actions/workflows/test.yml"><img src="https://github.com/HyacinthLo/basalt-colab/actions/workflows/test.yml/badge.svg" alt="Test Suite"></a>
  <a href="https://github.com/HyacinthLo/basalt-colab/releases/tag/prebuilt-v0.12.0-r2"><img src="https://img.shields.io/badge/Engine-Basalt%20v0.12.0--r2%20%2B%20fork%2Fmistral5--flash-2ea043" alt="Basalt v0.12.0-r2 + fork/mistral5-flash"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B%20%28zero%20deps%29-3776ab" alt="Python 3.11+ zero deps">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6e7681" alt="MIT License"></a>
</p>

</div>

---

## Highlights

- **Two mainline 400B+ MoE models in one unified `sm_120` prebuilt binary (`-DBASALT_MODELS=deepseek41,mistral5`):**
  - **DeepSeek V4.1 Flash (`deepseek41`, default — upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `main` @ `f1cbcf03a`):** **148–196 tok/s** decode on a single Colab G4 with 100% lossless `exact` routing, DSpark speculative decoding, elastic shared FP8 KV up to **1M**, **32 GiB** disk conversation cache, zero-idle-VRAM dynamic vision, and in-place rank-2 abliteration.
  - **Mistral 5 Flash (`mistral5`, 422B MXFP4 — fork [`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) `fork/mistral5-flash`):** **~102–119 tok/s** conversational/prose on Colab G4 *(fork benchmark: ~532 tok/s structured, 7.4–7.9K tok/s prefill)* with dual-stream `vfile` HTTPS Range loading (`~27 MiB` local metadata + `1.90 GiB` transient RAM abliteration overlay), default **elastic multi-slot Host RAM KV + shared GPU CLOCK slot pool** (`--kv-resident host`, up to `1M × 4`), MTP speculative decoding (`spec 4`), dynamic vision, and in-place rank-1 `MXFP8`+`BF16` abliteration.
- **One-command coding agent setup:** Native `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/models/{id}`, `/v1/cache/clear`, and `/apply-template` behind `http://127.0.0.1:18080`, with live-synced configs for **DeepSeek Harness (`dsh`)**, **Claude Code**, **Codex CLI**, **OpenCode**, Cursor, and SDKs.
- **Built-in Web Control Console:** Switch models & quants, start/stop G4, hot-reload `config.toml`, copy client configs, watch live `tok/s` & VRAM hit rate, and track Compute Unit (CU) spend at `/_console`.
- **Strong cost protection:** Automatic idle stop, hard session cap, instant disconnect cancel, detached watchdog, and VM-side backstop timer.

---

## Quick Start

**Requirements:** Python **3.11+**, OpenSSH (`ssh`, `ssh-keygen`), and a **Google AI Pro** (200 CU/mo) or **Colab Pro** (100 CU/mo) subscription. Works on Linux, macOS, and Windows (including WSL2, Docker/SSH, and Termux).

```bash
# Install globally with uv (recommended)
uv tool install git+https://github.com/HyacinthLo/basalt-colab.git

# Or clone & install editable
git clone https://github.com/HyacinthLo/basalt-colab.git && cd basalt-colab
pip install --no-deps --no-build-isolation -e .
```

Start your G4 endpoint (first run automatically installs `google-colab-cli==0.8.1` and walks through Google OAuth):

```bash
basalt-colab up                         # default DeepSeek V4.1 Flash 1214 STQ-1.75 v2 (~100s boot, 148–196 tok/s, 4.8K cold prefill)
basalt-colab up --quant ud-iq1_m        # DeepSeek V4.1 Flash 1214 UD-IQ1_M (fast ~88s boot, 168–208 tok/s)
basalt-colab up --model mistral5        # Mistral 5 Flash 422B MXFP4 (~2.9–3.6m boot, Host RAM KV + abliterated, ~102–119 tok/s)
basalt-colab console                    # open http://127.0.0.1:18080/_console (0 CU)
basalt-colab connect dsh                # print config for dsh | claude | codex | opencode | openai
basalt-colab down                       # stop G4 immediately (0 CU)
```

---

## Supported Models, Sources & Measured Performance

### Engine, Weights & Abliteration Sources

All URLs, branch/commit pins, and SHA-256 digests are defined in [`basalt_colab/vm/manifest.json`](basalt_colab/vm/manifest.json) (the single source of truth):

| Component | Source Repository | Pinned Ref / Artifact | Notes |
| --- | --- | --- | --- |
| **Upstream engine** (`deepseek41`) | [`jesdga95/basalt`](https://github.com/jesdga95/basalt) | `main` @ `f1cbcf03a` *(post-`v0.12.0`)* | Official Basalt base engine (`deepseek41`, Web UI, OpenAPI, Dynamic Vision, Elastic KV) |
| **Unified fork engine** (`deepseek41` + `mistral5`) | [`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) | Branch `fork/mistral5-flash` @ `a5d6042c3` | Synced upstream `main` + **Mistral 5 Flash 422B** (elastic multi-slot `--kv-resident host`, shared GPU CLOCK pool, MTP); built into [`prebuilt-v0.12.0-r2`](https://github.com/HyacinthLo/basalt-colab/releases/tag/prebuilt-v0.12.0-r2) (`sm_120`) with Colab G4 patches |
| **`deepseek41` · `stq-1.75`** *(default)* | [`florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) | `DeepSeek-V4.1-Flash-1214-STQ-1.750bpw-v2.basalt` | `300 GB` (`v3`) · base: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (`0.0735` KLD / `93.11%` Top-1) |
| **`deepseek41` · `ud-iq1_m`** *(fast boot)* | [`jesdga/DeepSeek-V4.1-Flash-1214-Basalt`](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt) | `DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt` | `260 GB` (`v3`) · Unsloth Dynamic V3.1 1-bit quantization |
| **`deepseek41` abliteration** *(default on)* | [`mrfakename/DeepSeek-V4.1-Flash-1214-abliterated`](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated) | `abliteration-edit.npz` @ `3c7192a4` | Rank-2 `43 KB` edit (`80/80` tensors, applied in place via `abliterate.c`, SHA-256 verified) |
| **`mistral5` · `mxfp4`** | [`artifact882/Mistral-5-Flash-Basalt`](https://huggingface.co/artifact882/Mistral-5-Flash-Basalt) | `Mistral-5-Flash-Preview-MXFP4.basalt` | `228 GB` (`v2`) · base: [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (`422B`, official HF name for Mistral 5 Flash Preview) |
| **`mistral5` abliteration** *(default on)* | [`mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated`](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated) | `abliteration-edit.npz` @ `a15acae2` | Rank-1 `25 KB` edit (`64/64` `MXFP8`/`BF16` tensors, applied in place via `abliterate.c`, SHA-256 verified) |

> **Note:** Mistral 5 Flash is **not** part of upstream `jesdga95/basalt` — it is supported via our fork [`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) (`fork/mistral5-flash`). Canonical preset IDs match Basalt CMake targets (`deepseek41`, `mistral5`; legacy alias `mistral5-flash` remains accepted). Passing `--uncensor-scale 0` disables in-place abliteration for either model.

### Measured Performance (Single Colab G4 · RTX PRO 6000 Blackwell 96 GB)

Measured with `176.9 GiB` host RAM, lossless `exact` routing, speculative draft, and mrfakename in-place abliteration enabled by default:

| Metric | `deepseek41` · `stq-1.75` *(default · 1214 STQ)*<sup>1</sup> | `deepseek41` · `ud-iq1_m` *(1214 fast boot)*<sup>2</sup> | `mistral5` · `mxfp4` *(422B · fork)*<sup>3</sup> |
| --- | --- | --- | --- |
| Pack size / storage | 300 GB (`v3`) · `ram+ram` (`Q5_K` `125.9 GiB` @ `262K×1` / `Q4_K` `103.0 GiB` @ `1M×4`, 0 SSD) | 260 GB (`v3`) · `ram+ram` (0 SSD I/O) | 228 GB (`v2`) · `ld_preload` dual-stream (`experts`+`gguf`) + `1.9 GiB` RAM overlay |
| Abliteration (default) | **1214** rank-2 (`80/80` `MXFP8`, max err `0.0023`) | **1214** rank-2 (`80/80` `Q8_0/Q5_K/Q6_K`, KL `0.052`) | **Mistral 5** rank-1 (`64/64` `MXFP8/BF16`, refusals `99→5`, KL `0.015`) |
| KV cache (default) | Elastic FP8 KV in VRAM (`0.97 GiB @ 1M` shared pool) | Elastic FP8 KV in VRAM (`0.97 GiB @ 1M` shared pool) | **Elastic Host RAM KV** (`--kv-resident host`, shared `217 MiB` GPU slot pool at `1M × 4`) |
| Cold start (`prebuilt`) | **`100s`** (`pfetch_c` `w=64` @ **3.7–4.2 GB/s** + Wave-2 Engram overlap, `9.5s` load) | **`88s`** (`9s` prebuilt, `2s` abliterate, `10.7s` load) | **`172s` (2m 52s)** (`6s` stage, `3s` overlay abliterate, `145s` stream load; **5.35× faster** vs `920s` baseline) |
| Decode speed | **148–196 tok/s** (code/JSON **173–183**, zh **120–150**) | **191.9 tok/s** codegen · **208.2 tok/s** tool calls | **~102–119 tok/s** conv/prose *(fork bench: ~532 tok/s structured, `spec 4`)* |
| Prefill / Vision | **4,829 tok/s** cold / **5,521 tok/s** warm 13.2K prefill (`0 ms` Engram I/O) | **178.6 tok/s** dynamic vision (`520 ms` encode) | *(fork bench: **7.4–7.9K tok/s** prefill)* · in-engine dynamic vision |
| APIs & Concurrency | Full OpenAI & Anthropic APIs · default **`1M × 4` slots** (`--profile solo` for 1-slot peak) | `/v1/{chat,completions,responses,messages}` · default **`1M × 4`**, `159 tok/s` 2-stream | Full OpenAI & Anthropic APIs · default **`1M × 4` slots** (elastic mapped Host KV + shared GPU slot pool; `--profile solo` for 32-row MTP) |

<sub><sup>1</sup> Live Colab G4 verified on `HyacinthLo/basalt` `fork/mistral5-flash` (`v0.12.0` base) + `florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt` (`1.750bpw-v2`, `0.0735` KLD / `93.11%` Top-1). With `pfetch_c` (`libcurl`, `w=64, chunk=64M`, in-process `Q6_K→Q5_K` transcode) and Wave-2 Engram overlap: **`100s` VM boot** (`11s` prebuilt, `41.3s @ 3,362 MB/s` avg / `3,714 MB/s` peak backbone, `5s` abliterate + meta, `9.5s` load placing `84.4 GiB` VRAM + `37.5 GiB` RAM, `43.1s @ 3,743 MB/s` avg / **`4,188 MB/s` peak** Engram starting during Wave 2 so only `39s` remains after `weights loaded`, `4.1 GiB` free RAM, `0` swap, `0` SSD). Versus legacy disk-spilled raw `Q6_K`, streaming `Q6_K→Q5_K` (`cos=0.9993` / `28.4 dB`) cut 13.2K cold prefill from `12.40s` (`25,815` SSD reads) to `2.74s` (`4,829 tok/s`, **4.53× faster**), 3.4K cold prefill from `7.55s` to `1.61s` (**4.70× faster**), and lifted decode by `+6.6%` to `+37.6%` (mean `160.6 tok/s`, short-run R1 peak `196.3 tok/s`).</sub><br>
<sub><sup>2</sup> Live Colab G4 E2E verified (`16/16` pass) on `jesdga/DeepSeek-V4.1-Flash-1214-Basalt` (`UD-IQ1_M`, `88s` VM boot, `9s` prebuilt + `uv.lock`, `2s` 80/80 abliterate, `10.7s` load placing `80.6 GiB` VRAM + `51.3 GiB` RAM, `model.basalt` punched to `1.6 GiB`, `191.9 tok/s` sustained 512-tok codegen, `208.2 tok/s` parallel tool calling, `167.5 tok/s` Anthropic `/v1/messages`, `178.6 tok/s` dynamic vision).</sub><br>
<sub><sup>3</sup> Live Colab G4 verified on `HyacinthLo/basalt` `fork/mistral5-flash` + `artifact882/Mistral-5-Flash-Basalt` (`MXFP4`, `227.62 GiB`) with `BASALT_LOADER_STREAM_ORDER=1`, dual-region `basalt_vfile.c` sliding-window prefetcher (auto preemption/resume, idle `munmap`), and compact `1.90 GiB` RAM abliteration overlay (reclaimed post-load): VM cold boot dropped from **`920s` (15m 20s)** baseline (`77s` stage + `824.9s` load @ ~`260 MB/s`) to **`216s`** (R1, `64×32 MiB`, `experts` @ `3,234 MB/s` avg / `3,658 MB/s` peak) and **`172s` (2m 52s, 5.35× faster)** in R3 even during an `1,850 MB/s` HF CDN window (`6s` stage, `3s` abliterate, `145.1s` load with `gguf` resuming in `14.5s @ 1,804 MB/s`, `18–20 GiB` free RAM, `0` swap, `923 MiB` free VRAM, `102.2–118.0 tok/s`, `ttft=0.2s`, `pcie=0.0%`; current `main` uses `PREFETCH 64 32 128` with frontier tail hedging). Structured/prefill figures are from the `HyacinthLo/basalt` `fork/mistral5-flash` benchmark; abliteration refusal/KL metrics (`99→6` chat / `99→5` think refusals, KL `0.015`) are from `mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated`.</sub>

---

## Coding Agents & Console

```bash
basalt-colab connect [dsh|claude|codex|opencode|openai]   # live-synced client config
eval "$(basalt-colab env)"                                # export OPENAI_* / ANTHROPIC_* / BASALT_API_KEY
basalt-colab ask --image error.png "Explain this trace"   # one-shot CLI with vision & stdin piping
```

Once G4 is running, `http://127.0.0.1:18080/` proxies directly to Basalt's native Web UI, while `http://127.0.0.1:18080/_console` stays available anytime (even when G4 is off) for model/quant switching, lifecycle control, live telemetry, `config.toml` editing, and 14-day CU charts. See the **[User Guide](docs/guide.md)** for per-client details and configuration.

---

## How It Works

```mermaid
flowchart TB
  subgraph Local["Your Machine"]
    Clients(["Coding Agents & Browser"])
    Gateway("Local Gateway :18080 · /_console & /v1/*")
    Clients <--> Gateway
  end

  subgraph G4["Google Colab G4 VM · Blackwell 96 GB"]
    Basalt("gate.py -> Unified Basalt fork (main + mistral5, sm_120)")
    VRAM["96 GB VRAM · Hot Experts + KV / Slot Cache"]
    RAM["176 GB RAM · Remaining Experts + Engram / Host KV"]
    SSD[("Local SSD · 32 GiB Conv Cache")]
    Basalt --> VRAM
    Basalt --> RAM
    Basalt -.-> SSD
  end

  Gateway <-->|"SSH Tunnel (google-colab-cli)"| Basalt

  classDef control fill:#388bfd1a,stroke:#388bfd,stroke-width:1.5px
  classDef vram fill:#2ea0431f,stroke:#2ea043,stroke-width:1.6px
  classDef ram fill:#388bfd1a,stroke:#388bfd,stroke-width:1.5px
  classDef ssd fill:#d299221a,stroke:#d29922,stroke-width:1.5px,stroke-dasharray:5 3

  class Clients,Gateway,Basalt control
  class VRAM vram
  class RAM ram
  class SSD ssd

  style Local fill:#6e76810f,stroke:#8b949e,stroke-width:1.2px,stroke-dasharray:4 4
  style G4 fill:#6e76810f,stroke:#8b949e,stroke-width:1.2px,stroke-dasharray:4 4
```

- **MCP-first allocation & pure-local CLI bridge:** Allocates G4 via Colab Remote MCP (`https://colaboratory.googleapis.com/mcp`, reusing `google-colab-cli`'s OAuth credentials with pure-local subprocess IPC and parent-process stdlib OAuth refresh, falling back to `colab new` automatically) and hands the runtime natively to `google-colab-cli` for upload, `exec`, SSH tunnel (`gate.py` -> unified Basalt fork), and dual-verified teardown. Serves `/_console`, Basalt's native Web UI (`/`), and OpenAI/Anthropic `/v1/*` endpoints on `:18080`.
- **100% VRAM + RAM weight residency:** Hot experts stay in 96 GB VRAM and remaining experts + Engram stay in host RAM — disk/hybrid weight spillover is completely disabled (packs exceeding VRAM + RAM fail fast in ~1s). DeepSeek V4.1 Flash uses `pfetch_c` tmpfs staging with punch-on-read + streaming `Q6_K→Q4_K`/`Q5_K` Engram overlapped with Wave 2; Mistral 5 Flash uses dual-stream `basalt_vfile.c` HTTPS Range staging (`~27 MiB` local metadata + transient `1.90 GiB` RAM overlay for abliterated tensors, frontier tail hedging) and defaults to elastic multi-slot Host RAM KV (`--kv-resident host`).
- **Fast boot & in-place abliteration:** Uses a single SHA-256 verified unified `sm_120` prebuilt binary built from [`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) (`fork/mistral5-flash` @ `a5d6042c3`, synced to upstream `jesdga95/basalt` `main` @ `f1cbcf03a`, `-DBASALT_MODELS=deepseek41,mistral5`; `--basalt-ref` compiles from `basalt_repo` on G4) + standalone OpenMP `abliterate` applying mrfakename's model-matched edit in place (`DS4.1 1214`: 80/80 rank-2; `Mistral 5 Flash`: 64/64 rank-1 `MXFP8`+`BF16`, ~3–5s, zero decode overhead).

See **[Architecture & Engineering](docs/architecture.md)** for full-RAM staging, Mistral 5 Flash `vfile` streaming, Colab G4 patches, and local development commands.

---

## Cost & Safety

Colab G4 bills **~12.35 CU/hour** while running and **0 CU** when stopped (~16 hrs/mo on Google AI Pro, ~8 hrs/mo on Colab Pro). Six independent safeguards protect your balance:

- **0.5s disconnect cancel** aborts active GPU decode if a client hangs up, and **orphan-boot abort** (`30s`) cancels cold starts with no waiting clients.
- **Idle auto-stop** (`30 min`, hot-reloadable) and **hard session cap** (`6 hr`, hot-reloadable) stop G4 automatically.
- A **detached local watchdog** (survives proxy `SIGKILL`) and a **VM-side hard-cap timer** (wipes `/content/secrets` if your laptop sleeps) act as final backstops.

---

## Documentation & License

- **[User Guide](docs/guide.md)** — Control Console, coding agents, `config.toml` & profiles, and troubleshooting.
- **[Architecture & Engineering](docs/architecture.md)** — Engine/weight pins, storage tiers, Mistral 5 Flash `vfile` streaming & abliteration, Colab G4 patches, and dev verification.
- **[AGENT_START_HERE.md](AGENT_START_HERE.md)** — Compact codebase map and rules for AI coding agents.

MIT License ([LICENSE](LICENSE)). Built on upstream [jesdga95/basalt](https://github.com/jesdga95/basalt) (`main` @ `f1cbcf03a`), our fork [HyacinthLo/basalt](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) (`fork/mistral5-flash` for Mistral 5 Flash), DeepSeek V4.1 Flash packs by [florian862-art](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) & [jesdga](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), Mistral 5 Flash pack by [artifact882](https://huggingface.co/artifact882/Mistral-5-Flash-Basalt), `abliteration-edit.npz` releases by [mrfakename](https://huggingface.co/mrfakename) ([DS4.1 1214](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated), [Mistral 5 Flash](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated)), Google's [google-colab-cli](https://github.com/googlecolab/google-colab-cli), and inspired by [leonxger/deepseek-colab](https://github.com/leonxger/deepseek-colab).
