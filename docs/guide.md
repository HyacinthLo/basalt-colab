# User Guide

Day-to-day reference for connecting coding agents, customizing `config.toml`, and troubleshooting `basalt-colab`.

> For full CLI flags and current config values, run `basalt-colab --help` or `basalt-colab config show` (the CLI is always the authoritative schema).

---

## 1. Control Console & Basalt Web UI

```bash
basalt-colab console            # starts local proxy (0 CU) and opens /_console
basalt-colab console --no-open  # starts local proxy without launching a browser
```

- **Control Console (`http://127.0.0.1:18080/_console`)**: Auto-authenticates via `#key=` URL fragment (stored in `localStorage` and stripped from the address bar). Lets you start/stop/restart G4, copy live-synced client configs, edit and hot-reload `config.toml`, watch live `tok/s` & VRAM hit rate, and inspect 14-day CU spend (`usage.jsonl`).
- **Basalt Web UI (`http://127.0.0.1:18080/`)**: Proxies natively to Basalt's built-in chat and diagnostics UI once G4 is ready; automatically serves `/_console` while G4 is off or booting.

---

## 2. Connecting Coding Agents

All client snippets stay synced to your active model alias and `config.toml`:

```bash
basalt-colab connect                 # list supported clients
basalt-colab connect dsh             # DeepSeek Harness (~/.dsh/profiles/web/cordis.patch.yml)
basalt-colab connect claude          # Claude Code (~/.claude/settings.json)
basalt-colab connect codex           # Codex CLI (~/.codex/config.toml, Responses API)
basalt-colab connect opencode        # OpenCode (uses {env:OPENAI_API_KEY}; pass --write to save)
basalt-colab connect openai          # OpenAI / Anthropic SDKs, Cursor, curl
```

Useful flags: `--raw` (snippet body only), `--json`, `--sh`, `--powershell`, `--write` (for `opencode`).

### Client Notes

- **DeepSeek Harness (`dsh`)**: Generates an `llm-pi-ai` block mapping DeepSeek-V4.1 native effort tiers (`off: none`, `low`, `high`, `max`) and sets `input: [text, image]` automatically when `vision = "dynamic"`.
- **Claude Code**: Speaks `/v1/messages` directly. With `proxy.strict_model = false` (default), `claude-*` model names route automatically to your active DeepSeek pack and effort aliases (`minimal` → `low`, `medium`/`xhigh` → `high`, `ultra` → `max`) are normalized automatically.
- **Codex CLI**: Uses Basalt's native OpenAI Responses API (`wire_api = "responses"`).
- **OpenCode**: `basalt-colab connect opencode --write` saves `~/.local/state/basalt-colab/opencode.json` (Windows: `%LOCALAPPDATA%\basalt-colab\opencode.json`) referencing `{file:<state_dir>/api_key}` and prints the `OPENCODE_CONFIG=...` command. Without `--write`, it prints a git-safe snippet using `{env:OPENAI_API_KEY}`.

### Shell Environment Exports (`basalt-colab env`)

Exports `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, and `BASALT_API_KEY` (optionally filtered with `--dsh`, `--claude`, `--codex`, or `--opencode`):

```bash
# Linux / macOS / WSL2 / Git Bash
eval "$(basalt-colab env)"

# Windows PowerShell
basalt-colab env --powershell | Out-String | Invoke-Expression
```

### Terminal One-Shot & Vision (`basalt-colab ask`)

```bash
basalt-colab ask "Summarize how punch-on-read saves tmpfs memory."
git diff | basalt-colab ask --max "Review this diff for subtle bugs."
basalt-colab ask --image screenshot.png "Explain this error"
basalt-colab ask --no-think --max-tokens 256 "Write a Python binary search."
basalt-colab ask --hide-think --system "Be brief." "Compare FP8 vs FP16 KV."
```

---

## 3. Configuration, Profiles & Hot Reload

| Item | Linux / macOS | Windows |
| --- | --- | --- |
| Config file | `~/.config/basalt-colab/config.toml` | `%APPDATA%\basalt-colab\config.toml` |
| State & secrets (`0600`) | `~/.local/state/basalt-colab/` | `%LOCALAPPDATA%\basalt-colab\` |
| Override both | `BASALT_COLAB_HOME=/custom/dir` | `$env:BASALT_COLAB_HOME = "C:\custom\dir"` |

On first `setup` or `up`, legacy `./state/api_key` and `./state/id_ed25519` from older `deepseek-colab` checkouts are migrated automatically.

### Common Commands

```bash
basalt-colab config show                  # print full active config.toml (authoritative keys & defaults)
basalt-colab config wizard                # interactive terminal editor
basalt-colab config get quant             # read any leaf or dotted key
basalt-colab config set effort max        # hot-reloads live immediately
basalt-colab config profile solo          # persist lossless 1-slot profile
basalt-colab restart                      # apply cold engine changes cleanly
```

### Hot Reload vs Cold Restart

- **Hot (applied live, 0 downtime via `/_control/reload`):** `colab.idle_min`, `colab.max_hours`, `colab.wait_gpu`, `colab.wait_gpu_min`, `colab.orphan_boot_s`, `proxy.strict_model`, `basalt.effort`.
- **Cold (applied on next `up` / `restart`):** All engine-level `basalt.*` fields (`quant`, `pack_url`, `ref`, `max_context`, `max_running`, `kv`, `vision`, `spec`, `draft_experts`, `routing_mode`, `engram_cache_mib`, `conv_cache_mib`, `vram_reserve_mib`, `resident_budget_gib`, `answer_room`, `uncensor*`, `workers`, `sampling.*`).

### Performance Profiles

| Profile | `max_running` | `routing_mode` | `vram_reserve_mib` | Best For |
| --- | :---: | :---: | :---: | --- |
| **`exact`** *(default)* | `0` *(engine default: `1` in `v0.7.2+`; set `2..64` for concurrency)* | `exact` *(lossless)* | `450` | Daily coding & maximum VRAM expert residency (raise `max_running` for concurrent agents) |
| **`solo`** | `1` | `exact` *(lossless)* | `400` | Single-user max VRAM resident experts (`400 MiB` reserve), 100% lossless |
| **`balanced`** *(opt-in lossy)* | `0` *(engine default: `1` in `v0.7.2+`)* | `balanced` | `450` | Higher speed (including batched windows when `max_running >= 2`) when minor expert-tail approximation is acceptable |

### High-Value Tuning Notes

- **Quantization (`basalt.quant`):** `ud-iq1_m` *(default)* runs **DeepSeek-V4.1-Flash-1214** (`ram+ram`, 80s boot, parallel tool calling); `ud-iq2_xxs` (1017 2-bit), `1017-ud-iq1_m` (legacy 1017 1-bit), and `custom` (`--pack-url`) remain available and automatically match the right checkpoint abliteration edit.
- **Context (`basalt.max_context`):** Accepts `4096..1048576` (or `32K`..`1M`). With Basalt's shared FP8 KV pool, `262K` uses `0.24 GiB` and `1M` uses `0.97 GiB`.
- **Reasoning effort (`basalt.effort`):** Accepts `low`, `high` (default), `max`, or `1..100` in `config.toml` (use `basalt-colab ask --no-think` or `--effort none` to disable reasoning per call).
- **Abliteration (`basalt.uncensor_scale`):** `0.0` disables refusal removal, `1.0` is the default (`1214`: 80/80 tensors, `KL 0.052`; `1017`: 62/62 tensors, `KL 0.067`), `1.15–1.25` is stronger.
- **Sampling (`[basalt.sampling]`):** Optional engine defaults for `temperature`, `top_p`, `top_k`, `min_p`, and `presence_penalty`.

---

## 4. Troubleshooting

### Colab `503 Service Unavailable` When Allocating G4

Colab's regional G4 capacity is temporarily full or another session is using your quota:

```bash
basalt-colab up --wait-gpu 60   # server-hold-aware ~35–38s cycle up to 60 min (0 = unlimited)
colab sessions                  # check active Colab sessions
```

`--wait-gpu` disables `google-colab-cli`'s nested internal retries (`COLAB_CLI_ASSIGN_RETRIES=0`, `COLAB_CLI_REQUEST_TIMEOUT=90`) and adapts to Google's ~30.15s server-side long-poll on `POST /tun/m/assign`: after a confirmed `>=25s` server hold it sleeps only **3–6s** (~83% active window coverage at ~1.6 POST/min, `<=31s` cancel latency), while enforcing a `42–52s` floor on fast 503s and an escalating **3–7 min** cooldown on `429`/`412` throttle responses. On uncertain outcomes (`ReadTimeout`/`502`/`504`/`412`), it reconciles via `colab sessions` and aborts immediately if an unmanaged `[?]` orphan runtime appears so compute units never leak. Real auth/quota/`411`/rejected-accelerator errors fail fast (ignoring accidental status-code hex substrings in Colab notebook hashes); if a newly entitled account hits persistent 503s, open `https://colab.research.google.com/` once in a browser to accept Terms of Service. `basalt-colab` only manages its configured `[colab].session` (default `basalt-ds41`) and never touches your other Colab VMs.

### Headless Linux / WSL2 / Docker / SSH Keyring Errors

When D-Bus SecretService is unavailable, `basalt-colab` automatically injects [`basalt_colab_keyring.py`](../basalt_colab/keyring_shim/basalt_colab_keyring.py), delegating to native GNOME Keyring / KWallet when unlocked and falling back to an atomic `0600` file at `~/.local/state/basalt-colab/colab_keyring.json`. Export `PYTHON_KEYRING_BACKEND` if you want a custom backend.

### `google-colab-cli` Version or Python 3.11 Installer

`google-colab-cli==0.8.1` requires Python ≥ 3.12 internally. On Python 3.11 hosts, `basalt-colab setup` prefers `uv` so `colab` gets an isolated Python 3.12 tool environment. To pin manually:

```bash
uv tool install --force google-colab-cli==0.8.1
basalt-colab doctor
```

### Private Hugging Face Packs & Testing Upstream Basalt Branches

- **Private `.basalt` URL:** Export `HF_TOKEN=hf_...` before `basalt-colab up --pack-url "https://..."`. The token is staged in `/content/secrets/hf_hdr` (`0600`) and stripped on presigned CDN redirects.
- **Custom Basalt ref:** Pass `--basalt-ref main` (or set `basalt.ref`) to bypass the prebuilt binary and compile upstream Basalt from source on G4.

### Diagnostics & Clean Teardown

```bash
basalt-colab doctor          # local preflight check (0 CU)
basalt-colab status          # live tok/s, VRAM hit %, PCIe %, idle timer, CU balance
basalt-colab logs --local    # local proxy lifecycle and disconnect cancellations
basalt-colab logs --vm       # remote boot timeline, Basalt server.log & engine.log
basalt-colab down            # stop G4, wipe /content/secrets, record usage.jsonl, stop proxy
```
