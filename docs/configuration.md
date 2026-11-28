# Configuration & CLI Reference

`basalt-colab` uses a single declarative TOML configuration file (`config.toml`) shared across the CLI, detached local proxy, and Web Control Console.

> **Navigation:** [README](../README.md) · [简体中文](README.zh-CN.md) · [Clients](clients.md) · [How It Works](how-it-works.md) · [Troubleshooting](troubleshooting.md)

---

## 1. File Locations & Legacy Migration

| Item | Linux / macOS | Windows |
| --- | --- | --- |
| **Config** | `~/.config/basalt-colab/config.toml` | `%APPDATA%\basalt-colab\config.toml` |
| **State & secrets** | `~/.local/state/basalt-colab/` | `%LOCALAPPDATA%\basalt-colab\` |
| **Override both** | `BASALT_COLAB_HOME=/custom/dir` | `$env:BASALT_COLAB_HOME = "C:\custom\dir"` |

State files (`0600` on POSIX): `api_key`, `id_ed25519` (+ `.pub`), `colab_keyring.json` (Linux headless fallback), `session.json`, `serve.lock`, `serve.lck` (OS kernel lock), `usage.jsonl` (CU billing ledger), `opencode.json`, `basalt-colab.log`.

**Legacy migration**: On first `basalt-colab setup` or `up`, if `./state/api_key` or `./state/id_ed25519` exists from an older `deepseek-colab` checkout, it is automatically copied (`0600`) into the new state directory.

---

## 2. Complete `config.toml` Reference

```toml
# basalt-colab configuration (Basalt v0.6.0 + DeepSeek-V4.1-Flash on Colab G4)

[colab]
session = "basalt-ds41"  # Colab session name (isolated from your other Colab VMs)
idle_min = 30            # [HOT] auto-stop G4 after N idle minutes (0.01..120)
max_hours = 6            # [HOT] hard billing cap in hours (0.001..24)
min_balance = 5          # refuse to start if Colab balance < N CU (>= 0)
wait_gpu = false         # [HOT] keep retrying G4 allocation on 503 capacity errors
wait_gpu_min = 120       # [HOT] max wait minutes when wait_gpu = true (0 = unlimited, or 0.1..1440)
orphan_boot_s = 30       # [HOT] cancel cold boot if all waiting clients hang up (>= 0.5)

[proxy]
bind = "127.0.0.1"       # local proxy bind address
port = 18080             # local proxy port (1..65535)
strict_model = false     # [HOT] false = rewrite claude-*/gpt-* to active DeepSeek model

[basalt]
quant = "ud-iq1_m"       # "ud-iq1_m" | "ud-iq2_xxs" | "ud-q2_k_xl" | "custom"
pack_url = ""            # optional .basalt URL override (required for ud-q2_k_xl / custom)
ref = ""                 # empty = pinned manifest (v0.6.0 + SHA-256 verified prebuilt)
model_alias = ""         # empty = auto from quant (e.g. DeepSeek-V4.1-Flash-1017-UD-IQ1_M)
max_context = 262144     # per-slot context: 4096..1048576 (aliases 32K..1M) via native shared KV pool
parallel = 2             # concurrent slots (1..4)
kv = "fp8"               # "fp8" (0.24 GiB @ 262K, 0.97 GiB @ 1M) or "fp16"
vision = "dynamic"       # "dynamic" (0 MiB idle VRAM/RAM) or "off"
spec = 6                 # DSpark speculative window (0..8; 0 disables drafting)
draft_experts = 32       # DSpark GPU expert cache: 0, 32, 64, 96, or 128
routing_mode = "exact"   # "exact" (default, 100% lossless) or "balanced" (opt-in lossy)
pool_workers = 0         # 0 = Basalt auto CPU expert pool workers (or 1..128)
engram_cache_mib = 4096  # hybrid/SSD Engram RowCache in MiB (0..4096; auto-0 in ram+ram)
conv_cache_mib = 32768   # disk conversation cache in MiB (0..131072; $SSD_DIR/conv_cache)
vram_reserve_mib = 450   # VRAM headroom reserved for KV/activations (256..16384 MiB)
resident_budget_gib = 0  # 0 = auto-planned per storage tier (or 16..160 GiB)
answer_room = "auto"     # "auto" (or 0..65536) reserves output tokens so thinking never truncates answers
uncensor = true          # 43 KB rank-2 stochastic-rounding abliteration (0% decode penalty)
uncensor_scale = 1       # strength multiplier (0.0..2.0; 0=off, 1=default KL 0.067, 1.15-1.25=stronger)
effort = "high"          # [HOT] default reasoning effort: low, high, max, or 1..100
workers = 64             # parallel HTTP range download workers on VM (4..128)

[basalt.sampling]
# Optional engine-level sampling defaults (omitted = DeepSeek/Basalt native defaults)
# temperature = 1.0
# top_p = 0.95
# top_k = 0
# min_p = 0.0
# presence_penalty = 0.0
```

---

## 3. Hot Reload vs Cold Restart

Changes made via `basalt-colab config set`, `basalt-colab config profile`, or the Web Control Console automatically distinguish live-reloadable settings from engine-level settings:

| Reload Type | Fields | How Applied |
| --- | --- | --- |
| **Hot (live, 0 downtime)** | `colab.idle_min`, `colab.max_hours`, `colab.wait_gpu`, `colab.wait_gpu_min`, `colab.orphan_boot_s`, `proxy.strict_model`, `basalt.effort` | Applied immediately via `POST /_control/reload` without restarting G4 |
| **Cold (next boot / `restart`)** | `basalt.quant`, `basalt.pack_url`, `basalt.ref`, `basalt.model_alias`, `basalt.max_context`, `basalt.parallel`, `basalt.kv`, `basalt.vision`, `basalt.spec`, `basalt.draft_experts`, `basalt.routing_mode`, `basalt.pool_workers`, `basalt.engram_cache_mib`, `basalt.conv_cache_mib`, `basalt.vram_reserve_mib`, `basalt.resident_budget_gib`, `basalt.answer_room`, `basalt.uncensor*`, `basalt.workers`, `basalt.sampling.*` | Saved to `config.toml`; takes effect on next `basalt-colab restart` or `up` |

---

## 4. Performance Profiles (`basalt-colab config profile`)

| Profile | `parallel` | `routing_mode` | `vram_reserve_mib` | Best For |
| --- | :---: | :---: | :---: | --- |
| **`exact`** *(default)* | `2` | `exact` *(lossless)* | `450` | Daily coding & 2-stream agent workflows with 100% lossless routing |
| **`solo`** | `1` | `exact` *(lossless)* | `400` | Single-user max VRAM resident experts, 100% lossless |
| **`balanced`** *(opt-in lossy)* | `2` | `balanced` (`--route-prior 0.1 --route-tail-skip 5`) | `450` | Maximum throughput when minor expert-tail approximation is acceptable |

```bash
basalt-colab config profile solo        # persist lossless solo profile
basalt-colab up --profile solo          # one-off override for this session only
basalt-colab config set effort max      # hot-reloads live immediately
basalt-colab config get quant           # read any leaf or dotted key
basalt-colab config wizard              # interactive guided editor
```

---

## 5. Complete CLI Command Reference

| Command | Description |
| --- | --- |
| `basalt-colab setup` | Installs `google-colab-cli==0.8.0`, runs Google OAuth, creates keys & `config.toml` |
| `basalt-colab doctor` | Checks Python 3.11+, OpenSSH, Colab CLI version, OAuth balance, VM payload, config & port |
| `basalt-colab up [opts]` | Boots G4 (`-d`/`--detach`, `--quant`, `--pack-url`, `--profile`, `--routing-mode`, `--parallel`, `--uncensor-scale`, `--wait-gpu [MIN]`, `--no-notify`, `--basalt-ref`) |
| `basalt-colab restart [opts]` | Stops active G4, reloads `config.toml`, and boots fresh (keeps local proxy up) |
| `basalt-colab down [--all]` | Stops G4, wipes `/content/secrets`, writes `usage.jsonl`, stops detached proxy (`--all` also stops foreground `serve`) |
| `basalt-colab serve [--detached]` | Runs the local proxy in the foreground (`Ctrl+C` stops the GPU too) |
| `basalt-colab console [--no-open]` | Starts local proxy (0 CU) and opens `/_console#key=...` |
| `basalt-colab status` / `watch` | One-shot snapshot or live SSE terminal status bar (`tok/s`, VRAM hit %, PCIe %, idle countdown, CU) |
| `basalt-colab connect [CLIENT]` | Generates live-synced configs for `dsh`, `claude`, `codex`, `opencode`, `openai` |
| `basalt-colab env [opts]` | Prints live-synced `OPENAI_*`, `ANTHROPIC_*`, `BASALT_API_KEY` exports (`--sh`, `--powershell`, `--json`, `--dsh`, `--claude`, `--codex`, `--opencode`) |
| `basalt-colab ask [opts] TEXT` | Streams a one-shot prompt (supports `--image`, `--max`, `--effort`, `--no-think`, `--hide-think`, `--max-tokens`, `--system`, stdin pipe) |
| `basalt-colab config [show\|path\|wizard\|get\|set\|profile]` | Inspects or updates `config.toml` (auto hot-reloads live fields) |
| `basalt-colab logs [-f] [--local\|--vm]` | Tails local proxy log or fetches remote VM `timeline.txt`, `server.log`, and `engine.log` |
