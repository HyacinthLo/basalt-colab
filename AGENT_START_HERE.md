# AGENT_START_HERE (`basalt-colab`)

`basalt-colab` is a zero-dependency Python 3.11+ package (`dependencies = []`, Linux/macOS/Windows) that runs uncensored **DeepSeek-V4.1-Flash (`1214 STQ-1.75` [default, streaming `Q6_K→Q5_K` full-RAM Engram] / `1214 UD-IQ1_M` / `1017 UD-IQ2_XXS` / `1017-ud-iq1_m` / `custom`)** and **Mistral 5 Flash 422B (`mxfp4` [default Host RAM KV + in-place abliteration] / `custom`)** on a single Google Colab G4 (RTX PRO 6000 Blackwell 96 GB) via unified **Basalt v0.12.0**, behind a local OpenAI + Anthropic + Unified Control Console gateway.

```text
clients / browser --HTTP--> basalt-colab :18080 (/_console, /_control/*, /v1/*, /)
                              └── SSH tunnel --> G4 VM: gate.py :18080 --> basalt serve :18081
```

## Key Commands

| Command | Effect | Costs CU? |
| --- | --- | --- |
| `basalt-colab doctor` | verifies Python 3.11+, OpenSSH, Colab CLI, OAuth balance, Colab MCP, `config.toml`, VM payload & port | no |
| `basalt-colab setup` | installs Colab CLI, runs Google OAuth, generates keys & `config.toml`, migrates legacy `./state/` | no |
| `basalt-colab console [--no-open]` | starts local proxy (no GPU) and opens `/_console#key=...` | no |
| `basalt-colab up [--model deepseek41\|mistral5-flash] [--quant Q] [--kv-resident auto\|host\|0] [--profile exact\|solo\|balanced] [--alloc-backend auto\|mcp\|cli] [--wait-gpu [MIN]]` | allocates G4 (MCP-first + `colab` CLI takeover, CLI fallback), boots unified Basalt `v0.12.0` (~1.5–2 min DS4.1 / ~10–15 min M5F), prints endpoints | **yes (~12.35 CU/hr)** |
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
5. **Keep runtime zero-dependency (`dependencies = []`) and cross-platform** (Linux/macOS/Windows); verify with `ruff check basalt_colab`, `mypy basalt_colab`, and `python3 -m unittest discover -s tests -v`.

## Package Map

- [`basalt_colab/paths.py`](basalt_colab/paths.py): XDG config/state resolution (`BASALT_COLAB_HOME`), cross-platform OS kernel lock (`serve.lck`), unified thread-safe atomic writes (`atomic_write_bytes`/`atomic_write_text`), and legacy `state/` migration.
- [`basalt_colab/manifest.py`](basalt_colab/manifest.py) + [`basalt_colab/vm/manifest.json`](basalt_colab/vm/manifest.json): pinned unified Basalt `v0.12.0` (`deepseek41,mistral5`) ref/commit, prebuilt release archive URL/SHA-256, quant & model catalog, per-checkpoint/per-model abliteration edit URL/SHA-256, G4 CU/hr rate (`12.35`).
- [`basalt_colab/config.py`](basalt_colab/config.py): typed `config.toml` (`tomllib` + TOML writer), `BootOverrides` (including `model`, `quant`, `kv_resident`), centralized model-switch reconciliation (clears stale `pack_url`), `HOT_FIELDS` single source of truth, profiles (`exact`, `solo`, opt-in lossy `balanced`), validation, and `config_meta()`.
- [`basalt_colab/clients.py`](basalt_colab/clients.py): live-synced config & env generator for `dsh`, `claude`, `codex`, `opencode`, and `openai`.
- [`basalt_colab/usage.py`](basalt_colab/usage.py): append-only `usage.jsonl` CU billing ledger & daily/monthly aggregation.
- [`basalt_colab/colab.py`](basalt_colab/colab.py) + [`basalt_colab/keyring_shim/basalt_colab_keyring.py`](basalt_colab/keyring_shim/basalt_colab_keyring.py): Colab CLI wrapper, Linux headless `0600` keyring fallback, `vmx()`, `vm_logs()`, SSH builder, lockfile, LF-normalized tarball bundler, redacting logger (masks API keys, `Bearer` tokens, URL credentials, and sensitive query params).
- [`basalt_colab/mcp.py`](basalt_colab/mcp.py): zero-dependency Colab Remote MCP (`https://colaboratory.googleapis.com/mcp`) JSON-RPC client, cross-env `google-colab-cli` OAuth & `SessionState` handover bridge, GCP quota project auto-discovery/caching, proxy token refresh, and dual teardown verification.
- [`basalt_colab/proxy_nodes/`](basalt_colab/proxy_nodes/): modular zero-dependency exit proxy package (`uri.py` for `vless://`/`http://`/`https://` parsing & credential masking, `core.py` for Xray 26+/sing-box config generation & opt-in SHA-256 Xray-core installer, `manager.py` for `ProxyNodeManager`, 0-CU exit probe, and CLI `active_proxy_context`). Routes Colab control-plane allocation through the selected exit region while keeping SSH inference tunnels direct (`include_proxy=False`).
- [`basalt_colab/diagnostics.py`](basalt_colab/diagnostics.py): pure in-memory `BootTrace` snapshots, structured failure attribution (`classify_error`, including exit-proxy preflight & historical proxy attribution), live pre-allocation diagnostics (`build_alloc_diag`), and 0-CU fast-412 probe classification.
- [`basalt_colab/lifecycle.py`](basalt_colab/lifecycle.py): `VmState` (`StrEnum`) & `Manager` (MCP-first G4 allocation + native `colab` CLI takeover with automatic `colab new` fallback, idempotent `requestId` on `DEADLINE_EXCEEDED`, single-layer paced retries, `config_rev` optimistic-lock tracking, single-flight restart + atomic `if_off`, pending cold-change diffing, orphan-boot cancel, tunnel repair with MCP token refresh, SSE event pub/sub, cached Basalt telemetry, dual-verified watchdog/teardown).
- [`basalt_colab/proxy.py`](basalt_colab/proxy.py) + [`basalt_colab/console.py`](basalt_colab/console.py) + [`basalt_colab/web/console.html`](basalt_colab/web/console.html): HTTP proxy, CORS, `rewrite_request`, zero-polling `selectors` client-disconnect cancel, SSE `/_control/events`, serialized `/_control/config` (`409` conflict + `400` corrupt-TOML recovery), `/_control/nodes` exit-proxy API, single-flight `/_control/restart`, and static Control Console asset (model/quant switcher, pending cold-change banner, structured error recovery).
- [`basalt_colab/term.py`](basalt_colab/term.py) + [`basalt_colab/cli.py`](basalt_colab/cli.py): terminal UI helpers and strict `argparse` CLI entrypoint (`basalt-colab` / `python3 -m basalt_colab`).
- [`basalt_colab/vm/`](basalt_colab/vm/): packaged VM scripts (`boot.sh` with Stage 0 NVMe probe + DS4.1 & Mistral 5 Flash pipelines, `build.sh`, `serve.sh` with `--kv-resident host`, `patch_basalt.py` adapted for `v0.12.0`, `basalt_jobs.py`, `stage_flash.py` + `basalt_vfile.c`, `abliterate_basalt.py`, `abliterate.c` with `Q8_0`/`Q5_K`/`Q6_K`/`BF16`/`MXFP8`, `pfetch.py`, `gate.py`).
- [`docs/`](docs/): English user & engineering docs ([`guide.md`](docs/guide.md) for console/clients/config/troubleshooting, [`architecture.md`](docs/architecture.md) for storage tiers, Mistral 5 Flash staging/abliteration, Basalt `v0.12.0` patches & dev verification).

## Upstream Version Governance

Always verify upstream releases (`jesdga95/basalt`, `googlecolab/google-colab-cli`) before bumping pins, maintain the verified list in [`basalt_colab/vm/manifest.json`](basalt_colab/vm/manifest.json), and point `colab_cli` at the **latest verified version** so fresh installs receive the newest verified release while `basalt-colab doctor` flags unverified installs.

- **`google-colab-cli` verified matrix** (last audited `2026-12-07`):
  - **`0.8.1`** — **Verified & pinned default** (`colab_cli`). Fixes empty-POST HTTP 411 (`#316`), actionable `502`/`503`/`504`/`ReadTimeout` errors (`#308`), keeping local session records on failed unassign & stopping orphans by endpoint `colab stop -s <endpoint>` (`#315`), Git for Windows MSYS `ssh` support (`#295`), dropping `Origin` on `/colab/ssh` upgrade (`#325`), `colab ssh --force` (`#254`), `colab stop --all` (`#256`), `colab logout` (`#266`), Contents API timeouts (`#279`), and `exec` exit-code fixes (`#278`/`#280`/`#293`). Uses native Keychain / Windows Credential Manager on macOS & Windows; on Linux, `colab_env()` injects the zero-dep [`basalt_colab/keyring_shim/basalt_colab_keyring.py`](basalt_colab/keyring_shim/basalt_colab_keyring.py) (`FallbackFileKeyring`) which delegates to native GNOME Keyring / KWallet when available and falls back to an owner-only (`0600`) atomic file store on headless Linux/WSL2/Docker/SSH/Termux (with automatic migration from `0.7.5` `token.json`).
  - `0.7.5`, `0.7.6`, `0.8.0` — **Verified & supported** (`colab_cli_supported`). Existing installs continue to work; `basalt-colab doctor` notes `0.8.1` as the latest verified release.
  - `1.0.0` *(upcoming, upstream `#289`)* — **Watch closely**: migrates to Colab Public API + GCP quota project (`colab init-gcp-project`; opt-in preview via `--public-api` in `0.8.1`, off by default); requires explicit setup/OAuth adaptation & cross-platform verification before upgrading.
