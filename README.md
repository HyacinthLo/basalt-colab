<div align="center">

<h1>basalt-colab</h1>

<p>Run uncensored <b>DeepSeek-V4.1-Flash</b> on a single Google Colab G4 (Blackwell 96 GB), powered by <a href="https://github.com/jesdga95/basalt">Basalt v0.10.0</a>.<br>
Local OpenAI &amp; Anthropic gateway · Unified Web Control Console · Zero-dependency Python 3.11+ CLI.</p>

<p>
  <a href="https://github.com/HyacinthLo/basalt-colab/actions/workflows/test.yml"><img src="https://github.com/HyacinthLo/basalt-colab/actions/workflows/test.yml/badge.svg" alt="Test Suite"></a>
  <a href="https://github.com/HyacinthLo/basalt-colab/releases/tag/prebuilt-v0.10.0"><img src="https://img.shields.io/badge/Basalt-v0.10.0%20sm__120-2ea043" alt="Basalt v0.10.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B%20%28zero%20deps%29-3776ab" alt="Python 3.11+ zero deps">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6e7681" alt="MIT License"></a>
</p>

</div>

---

## Highlights

- **Fast, lossless inference:** **100–208 tok/s** decode on a single Colab G4 with 100% lossless `exact` routing, DSpark speculative decoding (native MXFP8/MXFP4 on `1214`, `Q8_0` on `1017`), elastic shared FP8 KV up to **1M** (`max_running = 0` uses Basalt `v0.7.2+`'s 1-slot default for max VRAM residency; set `2..64` for concurrent slots), **32 GiB** disk conversation cache, and zero-idle-VRAM dynamic vision.
- **One-command coding agent setup:** Native `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/models/{id}`, `/v1/cache/clear`, and `/apply-template` behind `http://127.0.0.1:18080`, with live-synced configs for **DeepSeek Harness (`dsh`)**, **Claude Code**, **Codex CLI**, **OpenCode**, Cursor, and SDKs.
- **Built-in Web Control Console:** Start/stop G4, hot-reload `config.toml`, copy client configs, watch live `tok/s` & VRAM hit rate, and track Compute Unit (CU) spend at `/_console`.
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
basalt-colab up                     # default 1214 UD-IQ1_M (88s boot, 168–208 tok/s)
basalt-colab up --quant ud-iq2_xxs  # 1017 2-bit tier (129s boot, 108–143 tok/s)
basalt-colab console                # open http://127.0.0.1:18080/_console (0 CU)
basalt-colab connect dsh            # print config for dsh | claude | codex | opencode | openai
basalt-colab down                   # stop G4 immediately (0 CU)
```

---

## Quantization Tiers & Measured Performance

Measured on a single Google Colab G4 (**RTX PRO 6000 Blackwell 96 GB**, 176.9 GiB RAM) with lossless `exact` routing, DSpark speculative draft (native MXFP8/MXFP4 on `1214`, `Q8_0` on `1017`), and in-place rank-2 abliteration active (`ud-iq1_m` defaults to **DeepSeek-V4.1-Flash-1214** with parallel tool calling and mrfakename 1214 80/80 abliteration; `--quant 1017-ud-iq1_m` and `--quant ud-iq2_xxs` stay available with 1017 62/62 abliteration):

| Metric | `ud-iq1_m` *(default · 1214 · `v0.10.0`)*<sup>1</sup> | `ud-iq2_xxs` *(1017 · `v0.6.1`)*<sup>1</sup> |
| --- | --- | --- |
| Pack size / storage mode | 260 GB (`BASALTMF v3`) · `ram+ram` (100% RAM+VRAM, 0 SSD I/O) | 285 GB (`BASALTMF v2`) · `ram+hybrid` (0 SSD experts, 80.1 GiB RAM Engram + 22.9 GiB SSD) |
| Checkpoint & quality | **1214** (parallel tool calls, KL `0.052` abliterated) · 1-bit Dynamic V3.1 | **1017** · KLD `0.2408` (**-13.4%** vs 1017 IQ1_M) · Top-1 `85.15%` |
| Cold start (`prebuilt` `sm_120`) | **88s** (`9s` prebuilt + `uv.lock`, `2s` 80/80 abliterate, `10.7s` load, `80.6 GiB` VRAM + `51.3 GiB` RAM) | **129s** (`14.6s` load, `4,366 MiB` free VRAM) |
| `/v1/chat/completions` | **191.9 tok/s** (512-tok codegen, `0.2s` TTFT, `97.5%` VRAM hit, `0.6%` PCIe, `acc=72%`) | **124.9–143.4 tok/s** (`0.7s` TTFT) |
| Parallel tool calling | **208.2 tok/s** (`0.3s` TTFT, `94.6%` VRAM hit, 2 parallel calls in `0.85s`, `acc=76%`) | Supported |
| `/v1/completions` *(raw)* | Verified (`0.30s` end-to-end) | **124.8 tok/s** (`0.2s` TTFT) |
| `/v1/responses` (Codex) | **138.8–193.8 tok/s** (`0.32s` e2e, single-channel `reasoning.summary` verified) | **110.0 tok/s** (`0.3s` TTFT) |
| `/v1/messages` (Claude Code) | **167.5 tok/s** (`0.1s` TTFT, `0.39s` e2e, `96.1%` VRAM hit) | **107.5 tok/s** (`0.6s` TTFT) |
| Multimodal vision (`--image`) | **178.6 tok/s** (`520 ms` single / `474 ms` 2-adjacent-image dynamic encode, `1.03–1.19s` e2e) | Supported |
| 9.4K long-prompt prefill | Supported (`0 ms` Engram overhead) | **2,045.2 tok/s** (`4.59s`, 0 Engram wait) |
| Concurrent decode | **159.0 tok/s** (`78.7 + 80.3`, 2 streams) | Supported (`max_running = 2..64` elastic KV pool) |

<sub><sup>1</sup> Live Colab G4 E2E verified (`16/16` pass) on Basalt `v0.10.0` + `DeepSeek-V4.1-Flash-1214-UD-IQ1_M` (`88s` VM boot, `9s` prebuilt + `uv.lock`, `2s` 80/80 abliterate, `10.7s` load placing `80.6 GiB` VRAM + `51.3 GiB` RAM, `model.basalt` punched to `1.6 GiB`, `191.9 tok/s` sustained 512-tok codegen [**+15%** vs `v0.8.0`], `208.2 tok/s` parallel tool calling, `167.5 tok/s` Anthropic `/v1/messages`, single-channel Codex `/v1/responses` thinking, `178.6 tok/s` single & adjacent 2-image dynamic vision, `/openapi.json`, `/apply-template`, and `POST /v1/cache/clear`; concurrent 2-stream & peak Responses numbers from `v0.5.7` 1017 baseline) and Basalt `v0.6.1` (`ud-iq2_xxs`, `1,256 MiB` VRAM & `4.3 GiB` RAM free after 9.4K prefill, 0 OOM).</sub>

---

## Coding Agents & Console

```bash
basalt-colab connect [dsh|claude|codex|opencode|openai]   # live-synced client config
eval "$(basalt-colab env)"                                # export OPENAI_* / ANTHROPIC_* / BASALT_API_KEY
basalt-colab ask --image error.png "Explain this trace"   # one-shot CLI with vision & stdin piping
```

Once G4 is running, `http://127.0.0.1:18080/` proxies directly to Basalt's native Web UI, while `http://127.0.0.1:18080/_console` stays available anytime (even when G4 is off) for lifecycle control, live telemetry, `config.toml` editing, and 14-day CU charts. See the **[User Guide](docs/guide.md)** for per-client details and configuration.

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
    Basalt("gate.py -> Basalt v0.10.0 (prebuilt sm_120)")
    VRAM["96 GB VRAM · Hot Experts + FP8 KV"]
    RAM["176 GB RAM · Remaining Experts + Engram"]
    SSD[("Local SSD · 32 GiB Conv Cache + Cold Tail")]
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

- **MCP-first allocation & local gateway:** Allocates G4 via Colab Remote MCP (`https://colaboratory.googleapis.com/mcp`, reusing `google-colab-cli`'s OAuth credentials with automatic `colab new` fallback) and hands the runtime natively to `google-colab-cli` for upload, `exec`, SSH tunnel (`gate.py` -> Basalt `v0.10.0`), and dual-verified teardown. Serves `/_console`, Basalt's native Web UI (`/`), and OpenAI/Anthropic `/v1/*` endpoints on `:18080`.
- **Zero-SSD-expert memory tiers:** Hot experts and elastic FP8 KV stay in 96 GB VRAM, the remaining experts stay in pinned host RAM (0 routed experts spill to SSD), punch-on-read reclaims the tmpfs backbone to `~1.6 GiB`, and hybrid tiers keep hot Engram windows in RAM with only the cold tail + `32 GiB` conversation cache on SSD.
- **Fast boot & in-place abliteration:** Uses a SHA-256 verified prebuilt `sm_120` binary (~6–14s, automatic `--basalt-ref` source fallback) and applies mrfakename's checkpoint-matched 43 KB rank-2 edit (`1214` 80/80 tensors or `1017` 62/62 tensors) in place (~3s, zero decode overhead).

See **[Architecture & Engineering](docs/architecture.md)** for staging tiers, lazy multi-window Engram, Basalt patches, and local development commands.

---

## Cost & Safety

Colab G4 bills **~12.35 CU/hour** while running and **0 CU** when stopped (~16 hrs/mo on Google AI Pro, ~8 hrs/mo on Colab Pro). Six independent safeguards protect your balance:

- **0.5s disconnect cancel** aborts active GPU decode if a client hangs up, and **orphan-boot abort** (`30s`) cancels cold starts with no waiting clients.
- **Idle auto-stop** (`30 min`, hot-reloadable) and **hard session cap** (`6 hr`, hot-reloadable) stop G4 automatically.
- A **detached local watchdog** (survives proxy `SIGKILL`) and a **VM-side hard-cap timer** (wipes `/content/secrets` if your laptop sleeps) act as final backstops.

---

## Documentation & License

- **[User Guide](docs/guide.md)** — Control Console, coding agents, `config.toml` & profiles, and troubleshooting.
- **[Architecture & Engineering](docs/architecture.md)** — Storage tiers, Engram optimization, Basalt `v0.10.0` patches, and dev verification.
- **[AGENT_START_HERE.md](AGENT_START_HERE.md)** — Compact codebase map and rules for AI coding agents.

MIT License ([LICENSE](LICENSE)). Built on [Basalt](https://github.com/jesdga95/basalt), DeepSeek-V4.1-Flash, Unsloth Dynamic V3.1 quantizations, mrfakename's `abliteration-edit.npz`, Google's `google-colab-cli`, and inspired by [leonxger/deepseek-colab](https://github.com/leonxger/deepseek-colab).
