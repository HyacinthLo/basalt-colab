# Control Console, Web UI & Coding Agents

`basalt-colab` exposes a single local gateway at `http://127.0.0.1:18080` speaking OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`), plus a self-contained Control Console and Basalt's native Web UI.

> **Navigation:** [README](../README.md) · [简体中文](README.zh-CN.md) · [Configuration](configuration.md) · [How It Works](how-it-works.md) · [Troubleshooting](troubleshooting.md)

---

## 1. Unified Control Console (`/_console`) & Basalt Web UI (`/`)

```bash
basalt-colab console           # starts local proxy (0 CU) and opens /_console auto-authenticated
basalt-colab console --no-open # starts local proxy without launching a browser
```

- **Control Console (`http://127.0.0.1:18080/_console`)**:
  - Self-contained dark UI (zero CDN dependencies).
  - Auto-authenticates via `#key=...` URL fragment (saved to `localStorage` and immediately stripped from the address bar; never sent over HTTP).
  - **Lifecycle**: start, restart, or stop your Colab G4 directly from the browser.
  - **One-Click Client Snippets**: live-synced, copy-ready configs and shell exports for every supported tool (`GET /_control/clients`).
  - **Single-Source `config.toml` Editor**: Quick Bar (`Profile`, `Quant`, `Effort`, `Idle`) + raw TOML editor with **Save & Apply** (hot-reload live) and **Save & Restart G4** (cold changes).
  - **Live Telemetry & Billing**: real-time Basalt `tok/s`, VRAM hit %, PCIe %, boot timeline, 14-day CU cost chart (`usage.jsonl`), and local/VM log viewer.
- **Basalt Native Web UI (`http://127.0.0.1:18080/`)**:
  - Once G4 is ready, `/` proxies natively to Basalt's built-in chat and diagnostics UI without rewriting any asset paths.
  - While G4 is off or booting, `/` automatically serves `/_console`.

---

## 2. Connecting Coding Agents (`basalt-colab connect`)

Every client integration is generated cleanly from your active `config.toml` and synced to the **currently running model alias** (so switching from `UD-IQ1_M` to `UD-IQ2_XXS` automatically updates snippets everywhere):

```bash
basalt-colab connect                 # list all supported clients
basalt-colab connect dsh             # DeepSeek Harness (cordis.patch.yml)
basalt-colab connect claude          # Claude Code (~/.claude/settings.json + env)
basalt-colab connect codex           # Codex CLI (~/.codex/config.toml, Responses API)
basalt-colab connect opencode        # OpenCode (opencode.json; pass --write to save)
basalt-colab connect openai          # OpenAI / Anthropic SDKs, Cursor, curl
```

Useful flags: `--raw` (snippet body only), `--json`, `--sh` (POSIX shell exports), `--powershell` (Windows PowerShell exports), `--write` (for `opencode`).

### Shell Environment Exports (`basalt-colab env`)

Export `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL`, `ANTHROPIC_BASE_URL`, `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_MODEL`, `ANTHROPIC_SMALL_FAST_MODEL`, and `BASALT_API_KEY` into your current shell in one line (or filter to one tool with `--dsh`, `--claude`, `--codex`, or `--opencode`):

```bash
# Linux / macOS / WSL2 / Git Bash
eval "$(basalt-colab env)"

# Windows PowerShell
basalt-colab env --powershell | Out-String | Invoke-Expression
```

---

## 3. Per-Client Notes

### DeepSeek Harness (`dsh`)

```bash
basalt-colab connect dsh --raw
```

Generates a ready-to-paste `llm-pi-ai` provider block for `~/.dsh/profiles/web/cordis.patch.yml`:
- Uses `apiKeyEnv: BASALT_API_KEY`, `supportsDeveloperRole: false`, `maxTokensField: max_tokens`.
- Maps DeepSeek-V4.1 native effort tiers (`off: none`, `low`, `high`, `max` — never emits unsupported `medium`).
- Automatically sets `input: [text, image]` when `vision != "off"` and `input: [text]` when `vision = "off"`.

### Claude Code

```bash
basalt-colab connect claude
```

Speaks Anthropic's native `/v1/messages` endpoint directly (`152.5 tok/s` on `UD-IQ1_M`, `100.4 tok/s` on `UD-IQ2_XXS`). When `proxy.strict_model = false` (default), requests targeting `claude-sonnet-*` / `claude-haiku-*` / `claude-opus-*` automatically route to your active DeepSeek-V4.1-Flash model, and compatibility effort aliases (`minimal` → `low`, `medium`/`xhigh` → `high`, `ultra` → `max`) are normalized automatically.

### Codex CLI

```bash
basalt-colab connect codex
```

Targets Basalt's native OpenAI Responses API (`wire_api = "responses"`, `193.8 tok/s` on `UD-IQ1_M`, `114.8 tok/s` on `UD-IQ2_XXS`).

### OpenCode

```bash
basalt-colab connect opencode --write
```

Writes `~/.local/state/basalt-colab/opencode.json` (Windows: `%LOCALAPPDATA%\basalt-colab\opencode.json`) referencing `{file:<state_dir>/api_key}` (never embeds plaintext keys inside JSON) and prints the `OPENCODE_CONFIG=...` launch command. Running `basalt-colab connect opencode` without `--write` prints a shareable snippet using `{env:OPENAI_API_KEY}` instead.

### OpenAI / Anthropic SDKs & Cursor

```bash
basalt-colab connect openai
```

Point any OpenAI-compatible client at `http://127.0.0.1:18080/v1` (or Anthropic client at `http://127.0.0.1:18080`) with your API key from `basalt-colab status`.

---

## 4. Terminal One-Shot & Multimodal CLI (`basalt-colab ask`)

Stream answers directly from the terminal with image inputs, stdin piping, and per-call effort control:

```bash
# Default effort (high)
basalt-colab ask "Compare Q5_K and IQ4_NL quantization for MoE Engram tables."

# Max reasoning effort + piped git diff
git diff | basalt-colab ask --max "Review this diff for subtle concurrency bugs."

# Multimodal vision input (Dynamic Vision: 0 MiB idle VRAM/RAM)
basalt-colab ask --image screenshot.png "Explain this stack trace and suggest a fix."

# Fast non-thinking answer with explicit token cap
basalt-colab ask --no-think --max-tokens 256 "Write a Python binary search."

# Hide <think> reasoning trace and print only final answer
basalt-colab ask --hide-think --system "Be brief." "What is FALLOC_FL_PUNCH_HOLE?"
```

Supported flags: `--effort <1-100|low|high|max|none>`, `--max`, `--no-think`, `--hide-think`, `--max-tokens N`, `--system TEXT`, `--image PATH` (repeatable).
