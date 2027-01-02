# User Guide

Day-to-day reference for connecting coding agents, customizing `config.toml`, and troubleshooting `basalt-colab`.

> For full CLI flags and current config values, run `basalt-colab --help` or `basalt-colab config show` (the CLI is always the authoritative schema).

---

## 1. Control Console & Basalt Web UI

```bash
basalt-colab console            # starts local proxy (0 CU) and opens /_console
basalt-colab console --no-open  # starts local proxy without launching a browser
```

- **Control Console (`http://127.0.0.1:18080/_console`)**: Auto-authenticates via `#key=` URL fragment (stored in `localStorage` and stripped from the address bar). Lets you start/stop/restart G4 (with single-flight restart & duplicate-start protection), copy live-synced client configs, edit and hot-reload `config.toml` (with `config_rev` optimistic locking across multiple tabs/CLI edits, pending cold-change banner, and corrupt-TOML recovery), watch live `tok/s` & VRAM hit rate, inspect 14-day CU spend (`usage.jsonl`), and see structured allocation/boot error attribution with one-click recovery actions.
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

- **DeepSeek Harness (`dsh`)**: Generates an `llm-pi-ai` block matching the active model's native effort tiers (`off: none`, `low`, `high`, `max` on DeepSeek V4.1; `low`, `high`, `max` on Mistral 5 Flash) and sets `input: [text, image]` automatically when `vision = "dynamic"`.
- **Claude Code**: Speaks `/v1/messages` directly. With `proxy.strict_model = false` (default), `claude-*` model names route automatically to your active model pack (`deepseek41` or `mistral5`) and effort aliases (`minimal` → `low`, `medium` → `high`, `xhigh` → `high` on DeepSeek / `max` on Mistral 5, `ultra` → `max`) are normalized automatically.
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

- **Hot (applied live, 0 downtime via `/_control/reload`):** `colab.idle_min`, `colab.max_hours`, `colab.wait_gpu`, `colab.wait_gpu_min`, `colab.orphan_boot_s`, `colab.alloc_backend`, `colab.mcp_quota_project`, `colab.control_proxy`, `proxy.strict_model`, `basalt.effort`.
- **Cold (applied on next `up` / `restart`):** All engine-level `basalt.*` fields (`model`, `quant`, `pack_url`, `ref`, `max_context`, `max_running`, `kv`, `kv_resident`, `vision`, `spec`, `draft_experts`, `routing_mode`, `engram_cache_mib`, `conv_cache_mib`, `vram_reserve_mib`, `resident_budget_gib`, `answer_room`, `uncensor*`, `workers`, `sampling.*`).

### Performance Profiles

| Profile | `max_running` | `routing_mode` | `vram_reserve_mib` | Best For |
| --- | :---: | :---: | :---: | --- |
| **`exact`** *(default)* | `4` *(shared 1M KV pool)* | `exact` *(lossless)* | `450` | Daily coding & parallel coding agents with 100% lossless exact routing |
| **`solo`** | `1` | `exact` *(lossless)* | `400` | Single-user peak throughput (`400 MiB` reserve, 32-row solo MTP on Mistral 5, `Q5_K` Engram at `262K` on DeepSeek V4.1) |
| **`balanced`** *(opt-in lossy)* | `4` | `balanced` | `450` | Higher batched speed when minor expert-tail approximation is acceptable (DeepSeek V4.1) |

### High-Value Tuning Notes

- **Model & Quantization (`basalt.model`, `basalt.quant`):** Canonical preset IDs match Basalt CMake targets (`deepseek41`, `mistral5`; legacy alias `mistral5-flash` remains accepted):
  - `deepseek41` *(default — upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `v0.12.0`)*: `stq-1.75` *(default)* uses [`florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt`](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt) (`1.750bpw-v2`, `0.0735` KLD / `93.1%` Top-1, streaming 100%-RAM Engram: `Q4_K` `103.0 GiB` with `~27 GiB` RAM headroom at default `1M × 4`, or `Q5_K` `125.9 GiB` at `262K × 1` / `BASALT_ENGRAM_TRANSCODE=q5k`, `~100s` boot, `4,829 tok/s` cold prefill, `148–196 tok/s` decode, 0 SSD I/O); `ud-iq1_m` uses [`jesdga/DeepSeek-V4.1-Flash-1214-Basalt`](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt) (`~88s` boot, `168–208 tok/s`); `custom` (`--pack-url`) is also supported.
  - `mistral5` *(fork [`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) `fork/mistral5-flash` — not in upstream `jesdga95/basalt` `v0.12.0`)*: `mxfp4` uses [`artifact882/Mistral-5-Flash-Basalt`](https://huggingface.co/artifact882/Mistral-5-Flash-Basalt) (base [`mistralai/NemoChonk-Flash-422B-A24B-Preview`](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview), `228 GB`, `~2.9–3.6 min` boot depending on HF CDN, `~102–119 tok/s` conv/prose on G4), or `custom` via `--pack-url`. Switch with `basalt-colab up --model mistral5` or the Web Console model switcher.
- **Context & KV Residency (`basalt.max_context`, `basalt.max_running`, `basalt.kv`, `basalt.kv_resident`):** Defaults to **`1M` (`1048576`)** context and **`4`** concurrent slots sharing the KV pool (accepts `4096..1048576` or `32K`..`1M`, and `max_running` `1..64` or `0` for engine default `1`). DeepSeek V4.1 uses elastic `fp8`/`fp16` KV in VRAM (`0.97 GiB @ 1M`). Mistral 5 Flash accepts `fp8`/`int8` KV and defaults `basalt.kv_resident = "auto"` to **Host RAM KV** (`--kv-resident host`): on Linux PCIe hosts without Host NUMA VMM (such as Colab G4), the unified fork uses **elastic mapped pinned host KV** (2–8 MiB demand-pinned extents returned immediately via `MADV_DONTNEED`) backed by a single **shared cross-slot GPU CLOCK slot pool** (`217 MiB` total for 4 slots vs `654 MiB` per-slot) and multi-slot lendable KV tail at default `1M × 4` concurrency (`--kv-resident 0` switches back to VRAM KV).
- **Reasoning effort (`basalt.effort`):** Aligned with official DeepSeek and Mistral 5 APIs:
  - **DeepSeek V4.1 Flash:** Native tiers `none` (thinking off), `low` (`50`), `high` (`75`, default), `max` (`100`), plus `1..100` numeric budgets; proxy normalizes DeepSeek official aliases (`minimal → low`, `medium / xhigh → high`, `ultra → max`).
  - **Mistral 5 Flash:** Native tiers `low`, `high` (default), `max` (no native `medium` or `none` — Mistral 5 always emits `[THINK]`, so `none`/`off` maps to `low`; proxy normalizes `minimal → low`, `medium → high`, `xhigh / ultra → max`, and numeric `1..100` directly to `low / high / max`).
  - Set `basalt.effort` in `config.toml` (`none`, `low`, `high`, `max`, or `1..100`, hot-reloaded live) or override per call (`basalt-colab ask --effort ...` / `--max` / `--no-think`).
- **Abliteration (`basalt.uncensor`, `basalt.uncensor_scale`):** Enabled by default (`1.0`) for both models (`0.0` or `uncensor = false` disables refusal removal; `1.15–1.25` is stronger). Automatically matches the active model using pinned `abliteration-edit.npz` files from Hugging Face: [`mrfakename/DeepSeek-V4.1-Flash-1214-abliterated`](https://huggingface.co/mrfakename/DeepSeek-V4.1-Flash-1214-abliterated) (`80/80` tensors, KL `0.052`) and [`mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated`](https://huggingface.co/mrfakename/NemoChonk-Flash-422B-A24B-Preview-abliterated) (`64/64` `MXFP8`+`BF16` tensors, KL `0.015`).
- **Sampling (`[basalt.sampling]`):** Optional engine defaults for `temperature`, `top_p`, `top_k`, `min_p`, and `presence_penalty`.

---

## 4. Troubleshooting

### G4 Allocation: Colab Remote MCP + `colab` CLI Takeover (and `503` / `FAILED_PRECONDITION` Retries)

By default (`colab.alloc_backend = "auto"`), `basalt-colab` allocates G4 runtimes through **Google Colab Remote MCP** (`https://colaboratory.googleapis.com/mcp`) reusing your existing `google-colab-cli` OAuth credentials via a pure-local subprocess bridge (zero network I/O inside the `colab` subprocess; OAuth2 token refresh and bounded XSSI-safe endpoint reconciliation run in the parent process via stdlib `urllib.request`). Once allocated, it writes the runtime directly into `google-colab-cli`'s `SessionState` store so `upload`, `exec`, SSH tunnel, and `stop` all run natively through `colab`:

```bash
basalt-colab doctor                                # check Colab MCP & quota project readiness (0 CU)
basalt-colab up --wait-gpu 60                      # MCP-first allocation with paced retries up to 60 min (0 = unlimited)
basalt-colab up --alloc-backend cli --wait-gpu 60  # force legacy `colab new` allocation path
basalt-colab config set mcp_quota_project MY_PROJ  # pin an explicit GCP X-Goog-User-Project (auto-discovered by default)
basalt-colab config set control_proxy http://127.0.0.1:7890  # optional HTTP(S) exit proxy for Colab APIs (SSH tunnel stays direct)
colab sessions                                     # inspect active Colab sessions
```

- **Optional control-plane exit proxy (`colab.control_proxy`):** Point `colab.control_proxy` (or `BASALT_COLAB_CONTROL_PROXY` / `--control-proxy`) at any local or remote HTTP(S) proxy (e.g., Clash / Mihomo / v2rayN / sing-box listening on `http://127.0.0.1:7890`) to route Colab allocation & control-plane APIs through another region while keeping the SSH inference tunnel direct. On `up`/`restart`, an unreachable proxy fails fast at 0 CU (without tearing down an active G4 on `restart`); on `down` / idle stop / watchdog teardown, an unreachable proxy automatically falls back direct so a stopped local proxy never strands a billing G4. Clear with `basalt-colab config set control_proxy direct`.

- **Auto-discovery & transparent fallback:** When `colab.mcp_quota_project` is blank, `basalt-colab` probes your active GCP projects with read-only `list_runtimes` and caches the working `X-Goog-User-Project` in `state/mcp_state.json`. If no GCP quota project is accessible (or MCP returns `403` / API disabled), `alloc_backend = "auto"` transparently falls back to legacy `colab new` (set `alloc_backend = "mcp"` to require MCP strictly, or `"cli"` to skip MCP).
- **Idempotent retries & server-hold pacing:** On MCP `DEADLINE_EXCEEDED`, `basalt-colab` preserves the identical UUID4 `requestId` so retries wait on the in-flight creation without spawning duplicate VMs, and reconciles newly created runtimes via `list_runtimes` (never touching pre-existing unrelated Colab sessions). Transient bridge errors are retried up to 3 times before falling back in `auto` mode. MCP `FAILED_PRECONDITION` and legacy `colab new` 503s both use single-layer server-hold-aware pacing (3–6s rest after a `>=25s` server hold; `42–52s` cycle floor on fast failures), while rate-limit responses (`RESOURCE_EXHAUSTED` / `429` / CLI `412`) trigger an escalating **3–7 min** cooldown.
- **Zero-leak handover & dual teardown:** `allocated_ts` is persisted immediately before registration so billing never includes queue wait time. If native `colab` CLI takeover fails or boot is cancelled mid-handover, `basalt-colab` retries once and then tears down the runtime. During `down`, idle auto-stop, hard cap, or `_watchdog` recovery, `basalt-colab` stops via `colab stop` and verifies deletion via MCP `list_runtimes` / `delete_runtime`, and refreshes >60 min proxy tokens via MCP `get_runtime` during tunnel repair. Real auth/quota/rejected-accelerator errors fail fast; if a newly entitled account hits persistent failures, open `https://colab.research.google.com/` once in a browser to accept Terms of Service. `basalt-colab` only manages its configured `[colab].session` (default `basalt-colab`) and never touches your other Colab VMs.

### Headless Linux / WSL2 / Docker / SSH Keyring Errors

When D-Bus SecretService is unavailable, `basalt-colab` automatically injects [`basalt_colab_keyring.py`](../basalt_colab/keyring_shim/basalt_colab_keyring.py), delegating to native GNOME Keyring / KWallet when unlocked and falling back to an atomic `0600` file at `~/.local/state/basalt-colab/colab_keyring.json`. Export `PYTHON_KEYRING_BACKEND` if you want a custom backend.

### `google-colab-cli` Version or Python 3.11 Installer

`google-colab-cli==0.8.1` requires Python ≥ 3.12 internally. On Python 3.11 hosts, `basalt-colab setup` prefers `uv` so `colab` gets an isolated Python 3.12 tool environment. To pin manually:

```bash
uv tool install --force google-colab-cli==0.8.1
basalt-colab doctor
```

### Private Hugging Face Packs & Custom Basalt Fork Refs

- **Private `.basalt` URL:** Export `HF_TOKEN=hf_...` before `basalt-colab up --pack-url "https://..."`. The token is staged in `/content/secrets/hf_hdr` (`0600`) and stripped on presigned CDN redirects.
- **Custom Basalt ref:** Pass `--basalt-ref <ref>` (or set `basalt.ref`) to bypass the prebuilt binary and compile from `manifest.json`'s `basalt_repo` ([`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt), e.g., `fork/mistral5-flash` for Mistral 5 Flash or `v0.12.0` for `deepseek41` only) on G4.

### Diagnostics & Clean Teardown

```bash
basalt-colab doctor          # local preflight check (0 CU)
basalt-colab status          # live tok/s, VRAM hit %, PCIe %, idle timer, CU balance
basalt-colab logs --local    # local proxy lifecycle and disconnect cancellations
basalt-colab logs --vm       # remote boot timeline, Basalt server.log & engine.log
basalt-colab down            # stop G4, wipe /content/secrets, record usage.jsonl, stop proxy
```
