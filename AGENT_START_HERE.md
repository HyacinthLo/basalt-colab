# AGENT_START_HERE (`basalt-colab`)

`basalt-colab` is a zero-dependency Python 3.11+ package (`dependencies = []`, Linux/macOS/Windows) that runs uncensored **DeepSeek V4.1 Flash (`1214 STQ-1.75` [default, `florian862-art`, streaming `Q6_K→Q4_K`/`Q5_K` full-RAM Engram] / `1214 UD-IQ1_M` [`jesdga`] / `custom`)** and **Mistral 5 Flash 422B (`mxfp4` [`artifact882`, default elastic multi-slot Host RAM KV + shared GPU CLOCK pool + in-place abliteration] / `custom`)** on a single Google Colab G4 (RTX PRO 6000 Blackwell 96 GB), strictly enforcing 100% VRAM + RAM full residency (no weight/Engram disk spillover). The unified `sm_120` engine is built from our fork [`HyacinthLo/basalt`](https://github.com/HyacinthLo/basalt/tree/fork/mistral5-flash) (`fork/mistral5-flash` @ `a5d6042c3`, synced to upstream [`jesdga95/basalt`](https://github.com/jesdga95/basalt) `main` @ `f1cbcf03a` — **Mistral 5 Flash is fork-only, not upstream**).

```text
clients / browser --HTTP--> basalt-colab :18080 (/_console, /_control/*, /v1/*, /)
                              └── SSH tunnel --> G4 VM: gate.py :18080 --> basalt serve :18081
```

## Key Commands

| Command | Effect | Costs CU? |
| --- | --- | --- |
| `basalt-colab doctor` | verifies Python 3.11+, OpenSSH, Colab CLI, OAuth balance, Colab MCP, `config.toml`, VM payload & port | no |
| `basalt-colab setup` | installs Colab CLI, runs Google OAuth, generates keys & `config.toml` | no |
| `basalt-colab console [--no-open]` | starts local proxy (no GPU) and opens `/_console#key=...` | no |
| `basalt-colab up [--model deepseek41\|mistral5] [--quant Q] [--kv-resident auto\|host\|0] [--profile exact\|solo\|balanced] [--alloc-backend auto\|mcp\|cli] [--control-proxy URL] [--wait-gpu [MIN]]` | allocates G4 (MCP-first + pure-local `colab` CLI bridge, CLI fallback; optional HTTP(S) control-plane proxy while SSH tunnel stays direct), boots unified Basalt fork (~1.5–1.8 min DS4.1 / ~2.9–3.6 min M5F), prints endpoints | **yes (~12.35 CU/hr)** |
| `basalt-colab restart [up opts]` | stops current G4, reloads `config.toml`, and boots fresh (keeps local proxy running) | **yes (~12.35 CU/hr)** |
| `basalt-colab status` / `watch` | endpoints, Basalt live telemetry (SSE push in `watch`), CU billing ledger, Colab balance | no |
| `basalt-colab config [show\|path\|wizard\|get\|set\|profile]` | inspect or edit `config.toml` (hot-reloads `HOT_FIELDS` live via `/_control/reload`) | no |
| `basalt-colab connect [dsh\|claude\|codex\|opencode\|openai]` / `env` | generates live-synced client config snippets or shell/PowerShell env exports | no |
| `basalt-colab ask [--max] [--effort V] [--image P] TEXT` | streams answer with multimodal image + piped stdin support | while GPU runs |
| `basalt-colab logs [-f] [--local\|--vm]` | tails local proxy log or fetches VM boot timeline + Basalt server/engine logs | no |
| `basalt-colab down [--all]` | stops G4 (CLI + MCP fallback), wipes `/content/secrets`, writes `usage.jsonl` entry, stops proxy | no |

## Agent Rules

1. **Always ask before starting a G4** (`up` / `restart` / `serve` / `/_control/up`) — G4 bills ~12.35 CU/hr.
2. **Never stop a user's running G4 without explicit instruction**, and always confirm `not running` after stopping when asked.
3. **Never leak `api_key`, OAuth tokens, or `HF_TOKEN`.**
4. **Never invoke `colab ssh --proxy-mode` for a session `colab sessions` does not list** — it silently creates a paid VM.
5. **Keep runtime zero-dependency (`dependencies = []`) and cross-platform** (Linux/macOS/Windows); verify with `ruff check basalt_colab tests`, `mypy basalt_colab`, and `python3 -B -m unittest discover -s tests -v`.

## Package Map

- [`basalt_colab/paths.py`](basalt_colab/paths.py): XDG config/state resolution (`BASALT_COLAB_HOME`), cross-platform OS kernel lock (`serve.lck`), and unified thread-safe atomic writes (`atomic_write_bytes`/`atomic_write_text`).
- [`basalt_colab/proc.py`](basalt_colab/proc.py): OS process identity & tree kill, kernel lockfile management, `child_env`, redacting `Logger` (masks API keys, `Bearer` tokens, URL credentials, sensitive query params), and file/key helpers.
- [`basalt_colab/manifest.py`](basalt_colab/manifest.py) + [`basalt_colab/vm/manifest.json`](basalt_colab/vm/manifest.json): SSOT catalog — `HyacinthLo/basalt` `fork/mistral5-flash` (synced to upstream `main` @ `f1cbcf03a`) @ `a5d6042c3`, `prebuilt-v0.12.0-r2` URL/SHA-256, pinned HF weight URLs (`florian862-art`, `jesdga`, `artifact882`), pinned `mrfakename` abliteration edit URLs/SHA-256, G4 CU/hr rate (`12.35`).
- [`basalt_colab/config.py`](basalt_colab/config.py): typed `config.toml` (`tomllib` + TOML writer), `BootOverrides`, centralized model-switch reconciliation, `HOT_FIELDS` single source of truth, profiles (`exact`, `solo`, opt-in lossy `balanced`), validation, and `config_meta()`.
- [`basalt_colab/clients.py`](basalt_colab/clients.py): live-synced config & env generator for `dsh`, `claude`, `codex`, `opencode`, and `openai`.
- [`basalt_colab/usage.py`](basalt_colab/usage.py): append-only `usage.jsonl` CU billing ledger & daily/monthly aggregation.
- [`basalt_colab/colab.py`](basalt_colab/colab.py) + [`basalt_colab/keyring_shim/basalt_colab_keyring.py`](basalt_colab/keyring_shim/basalt_colab_keyring.py): Colab CLI wrapper, Linux headless `0600` keyring fallback, `vmx()`, `vm_logs()`, SSH tunnel builder, HTTP client, session persistence, and LF-normalized VM tarball bundler.
- [`basalt_colab/mcp.py`](basalt_colab/mcp.py): zero-dependency Colab Remote MCP (`https://colaboratory.googleapis.com/mcp`) JSON-RPC client, pure-local `ColabCliBridge` IPC (zero network I/O inside `colab` subprocess + `COLAB_CLI_REQUEST_TIMEOUT=15` safety net), parent-process stdlib OAuth2 refresh with memory caching/grace period, bounded XSSI-safe endpoint reconciliation, GCP quota project caching, proxy token refresh, and dual teardown verification.
- [`basalt_colab/diagnostics.py`](basalt_colab/diagnostics.py): canonical allocation/VM error regexes, pure in-memory `BootTrace` snapshots, structured failure attribution (`classify_error`), live pre-allocation diagnostics (`build_alloc_diag`), and 0-CU fast-412 probe classification.
- [`basalt_colab/allocator.py`](basalt_colab/allocator.py): G4 MCP & CLI allocation retry loops (`alloc_via_mcp` absorbing up to 3 transient bridge errors, `alloc_via_cli`, `handover_mcp_runtime` persisting `allocated_ts` immediately before registration), server-hold-aware pacing (`alloc_retry_delay`), detached `_watchdog`, and dual-verified cloud teardown (`stop_cloud`).
- [`basalt_colab/lifecycle.py`](basalt_colab/lifecycle.py): `VmState` (`StrEnum`) & `Manager` (boot orchestration, `config_rev` optimistic-lock tracking, single-flight restart + atomic `if_off`, pending cold-change diffing, orphan-boot cancel, tunnel repair with MCP token refresh, SSE event pub/sub, cached Basalt telemetry).
- [`basalt_colab/proxy.py`](basalt_colab/proxy.py) + [`basalt_colab/console.py`](basalt_colab/console.py) + [`basalt_colab/web/console.html`](basalt_colab/web/console.html): decoupled `_ControlPlaneMixin` (`/_control/*`) & inference forwarding `Handler`, CORS, `rewrite_request`, zero-polling `selectors` client-disconnect cancel, SSE `/_control/events`, and static Control Console asset.
- [`basalt_colab/term.py`](basalt_colab/term.py) + [`basalt_colab/tui.py`](basalt_colab/tui.py) + [`basalt_colab/cli.py`](basalt_colab/cli.py): terminal formatting, interactive flows (`watch`, `config wizard`, `ask`, `setup`, control client helpers), and strict `argparse` CLI entrypoint (`basalt-colab` / `python3 -m basalt_colab`).
- [`basalt_colab/vm/`](basalt_colab/vm/): packaged VM payload (`_basalt_pack.py`, `boot.sh`, `build.sh`, `serve.sh`, `patch_basalt.py`, `basalt_jobs.py`, `engram_transcode_core.h`, `engram_transcode.c`, `pfetch_c.c`, `pfetch.py`, `stage_flash.py`, `basalt_vfile.c` [dual-stream + `OVERLAY` + preemption/resume + tail hedging], `abliterate_basalt.py`, `abliterate.c`, `gate.py`, `manifest.json`).
- [`docs/`](docs/): English user & engineering docs ([`guide.md`](docs/guide.md) for console/clients/config/troubleshooting, [`architecture.md`](docs/architecture.md) for engine/weight pins, storage tiers, Mistral 5 Flash `vfile` streaming/abliteration, Colab G4 patches & dev verification).

## Upstream Version Governance

Always verify upstream releases (`jesdga95/basalt` for `deepseek41` base, `HyacinthLo/basalt` `fork/mistral5-flash` for Mistral 5 Flash, `googlecolab/google-colab-cli`) before bumping pins, maintain the verified list in [`basalt_colab/vm/manifest.json`](basalt_colab/vm/manifest.json), and point `colab_cli` at the **latest verified version** so fresh installs receive the newest verified release while `basalt-colab doctor` flags unverified installs.

- **`google-colab-cli` verified matrix** (last audited `2026-12-07`):
  - **`0.8.1`** — **Verified & pinned default** (`colab_cli`). Fixes empty-POST HTTP 411 (`#316`), actionable `502`/`503`/`504`/`ReadTimeout` errors (`#308`), keeping local session records on failed unassign & stopping orphans by endpoint `colab stop -s <endpoint>` (`#315`), Git for Windows MSYS `ssh` support (`#295`), dropping `Origin` on `/colab/ssh` upgrade (`#325`), `colab ssh --force` (`#254`), `colab stop --all` (`#256`), `colab logout` (`#266`), Contents API timeouts (`#279`), and `exec` exit-code fixes (`#278`/`#280`/`#293`). Uses native Keychain / Windows Credential Manager on macOS & Windows; on Linux, `colab_env()` injects the zero-dep [`basalt_colab/keyring_shim/basalt_colab_keyring.py`](basalt_colab/keyring_shim/basalt_colab_keyring.py) (`FallbackFileKeyring`) which delegates to native GNOME Keyring / KWallet when available and falls back to an owner-only (`0600`) atomic file store on headless Linux/WSL2/Docker/SSH/Termux (with automatic migration from `0.7.5` `token.json`).
  - `0.7.5`, `0.7.6`, `0.8.0` — **Verified & supported** (`colab_cli_supported`). Existing installs continue to work; `basalt-colab doctor` notes `0.8.1` as the latest verified release.
  - `1.0.0` *(upcoming, upstream `#289`)* — **Watch closely**: migrates to Colab Public API + GCP quota project (`colab init-gcp-project`; opt-in preview via `--public-api` in `0.8.1`, off by default); requires explicit setup/OAuth adaptation & cross-platform verification before upgrading.
