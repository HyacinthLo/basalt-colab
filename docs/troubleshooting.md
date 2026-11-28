# Troubleshooting & Operations Guide

Practical diagnostics and fixes for Google Colab G4, OAuth, storage staging, and prebuilt binaries.

> **Navigation:** [README](../README.md) · [简体中文](README.zh-CN.md) · [Clients](clients.md) · [Configuration](configuration.md) · [How It Works](how-it-works.md)

---

## 1. Colab Returns `503 Service Unavailable` When Allocating G4

**Symptom**: `Start failed: no G4 GPU from Colab ... Service Unavailable`.

**Cause**: Colab's regional G4 pool is temporarily saturated, or your account already has an active G4 session consuming concurrent GPU quota.

**Fix**:
1. Queue automatically with `--wait-gpu`:
   ```bash
   basalt-colab up --quant ud-iq2_xxs --wait-gpu 60   # retry up to 60 min (0 = unlimited)
   ```
   `--wait-gpu` uses exponential backoff while failing fast on real auth/quota errors (and ignores hex `401`/`403` substrings inside random Colab notebook hashes).
2. Check whether an older session is still running:
   ```bash
   colab sessions
   ```
   `basalt-colab` manages only its configured `[colab].session` (default `basalt-ds41`) and never touches your other Colab VMs.

---

## 2. Headless Linux / WSL2 / Docker / SSH Keyring Errors

**Symptom**: `google-colab-cli` hangs or fails trying to unlock GNOME Keyring / D-Bus SecretService on a headless Linux box.

**How `basalt-colab` handles it**:
- Every `colab` invocation from `basalt-colab` automatically injects [`basalt_colab_keyring.py`](../basalt_colab/keyring_shim/basalt_colab_keyring.py) (`FallbackFileKeyring`), which delegates to native SecretService when unlocked and transparently falls back to an owner-only (`0600`) atomic file at `~/.local/state/basalt-colab/colab_keyring.json`.
- If you prefer a custom keyring backend, export `PYTHON_KEYRING_BACKEND=...` and `basalt-colab` will respect it.

---

## 3. `google-colab-cli` Version Mismatch or Python 3.11 Installer

**Symptom**: `basalt-colab doctor` reports an unverified `google-colab-cli` version or `pipx` fails on Python 3.11.

**Fix**:
- `google-colab-cli==0.8.0` requires Python ≥ 3.12 internally. When running `basalt-colab` on Python 3.11, `basalt-colab setup` automatically prefers `uv` (which provisions Python 3.12 in an isolated tool venv).
- To pin the latest verified CLI manually:
  ```bash
  uv tool install --force google-colab-cli==0.8.0
  basalt-colab doctor
  ```

---

## 4. Testing an Upstream Basalt Branch (`--basalt-ref`) or Prebuilt Fallback

- By default (`basalt.ref = ""`), `vm/build.sh` downloads the SHA-256 verified `prebuilt-v0.6.0` archive (`sm_120`, CUDA 13.0), checks all required patch symbols (`BASALT_ENGRAM_LAZY_OPEN`, `BASALT_ENGRAM_INFLIGHT`, `BASALT_WAVE_FETCH_CMD`, etc.), and skips the ~9 min CUDA compile (`build.sh` finishes in **~6–14s**).
- If the prebuilt check fails or you pass `--basalt-ref main`, `build.sh` transparently clones upstream Basalt, applies `vm/patch_basalt.py` (with exact anchor diagnostics if upstream code moved), and compiles on G4.
- To verify a private Hugging Face repo (e.g., self-hosted `UD-Q2_K_XL.basalt`), export `HF_TOKEN=hf_...` before `basalt-colab up --quant ud-q2_k_xl --pack-url "https://..."`. `basalt-colab` stages the auth header inside `/content/secrets/hf_hdr` (`0600`) and never leaks it to redirected presigned CDN hosts or logs.

---

## 5. Inspecting Boot & Engine Diagnostics

```bash
basalt-colab doctor          # local preflight (0 CU)
basalt-colab status          # live tok/s, VRAM hit %, PCIe %, idle countdown, CU cost
basalt-colab logs --local    # local proxy lifecycle, retries, disconnect cancellations
basalt-colab logs --vm       # remote timeline.txt + basalt server.log + engine.log
basalt-colab logs -f         # live tail of local proxy log
```

Key healthy lines to verify in `basalt-colab logs --vm`:
- `basalt built` within ~14s (prebuilt fast path).
- `abliteration applied (scale=1)` (62/62 tensors patched).
- `pin: VRAM ... MiB, model 1.6G` (punch-on-read reclaimed tmpfs backbone).
- `engram finalize (avail=... GiB): ram=... GiB (2 win) | ssd=... GiB (extra=0.00 GiB)` (in `ram+hybrid` / `wave+hybrid`).
- `slots 2 × up to 262144 ctx` (Basalt `v0.6.0` native shared KV pool active).

---

## 6. Cost & Clean Teardown Verification

`basalt-colab` enforces 6 independent layers of cost safety (see [How It Works](how-it-works.md#3-enhanced-local-gateway--6-layer-cost-protection)). To stop immediately and confirm zero billing:

```bash
basalt-colab down            # stops G4, wipes /content/secrets, records usage.jsonl, stops proxy
basalt-colab status          # confirms "session basalt-ds41 not running"
```
