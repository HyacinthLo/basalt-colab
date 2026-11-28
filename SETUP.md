# Setup & Developer Reference (`basalt-colab`)

> **Documentation Hub:** [README](README.md) · [简体中文](docs/README.zh-CN.md) · [Console & Clients](docs/clients.md) · [Configuration & CLI](docs/configuration.md) · [How It Works](docs/how-it-works.md) · [Troubleshooting](docs/troubleshooting.md)

## Installation

Requires **Python 3.11+**, OpenSSH (`ssh`, `ssh-keygen`), and a **Google AI Pro** or **Colab Pro** subscription. Zero third-party Python dependencies.

```bash
# Recommended: install as an isolated CLI tool with uv
uv tool install git+https://github.com/HyacinthLo/basalt-colab.git

# Or from a local clone
git clone https://github.com/HyacinthLo/basalt-colab.git && cd basalt-colab
pip install --no-deps --no-build-isolation -e .
```

- On first `basalt-colab setup` or `up`, `google-colab-cli==0.8.0` is installed automatically (preferring `uv` on Python 3.11 since `google-colab-cli` requires Python ≥ 3.12). On headless Linux / WSL2 / Docker / SSH, `basalt-colab` automatically provides a zero-dependency `0600` file keyring fallback when no D-Bus SecretService is available.
- Run `basalt-colab doctor` at any time to verify Python, OpenSSH, Colab CLI version, OAuth balance, `config.toml`, VM payload integrity, and local port availability.

## Next Steps

- **Connect coding agents & Control Console:** see [docs/clients.md](docs/clients.md) (`basalt-colab console`, `basalt-colab connect [dsh|claude|codex|opencode|openai]`, `eval "$(basalt-colab env)"`, `basalt-colab ask`).
- **Customize `config.toml`, profiles & paths:** see [docs/configuration.md](docs/configuration.md) (hot-reload vs cold-restart fields, `exact` / `solo` / `balanced` profiles, XDG paths, legacy `deepseek-colab` migration).
- **Prebuilt `sm_120` binaries, `--basalt-ref`, & Colab troubleshooting:** see [docs/troubleshooting.md](docs/troubleshooting.md).

## Prebuilt Basalt Binary & `--basalt-ref`

- By default (`basalt.ref = ""`), `vm/build.sh` downloads and verifies the pinned `prebuilt-v0.6.0` release archive from [`basalt_colab/vm/manifest.json`](basalt_colab/vm/manifest.json) (`prebuilt_url` + `prebuilt_sha256` + patch symbols), skipping the ~9 min CUDA compile (`build.sh` completes in **6–14s**). If unavailable or mismatched, it transparently falls back to building from source on G4.
- To test an upstream Basalt branch, tag, or commit:
  ```bash
  basalt-colab up --basalt-ref main
  ```

## Development & Offline Verification

```bash
ruff check basalt_colab
ruff check --no-respect-gitignore --select F,B,E9 basalt_colab tests scripts basalt_colab/vm/*.py
mypy basalt_colab
bash -n basalt_colab/vm/*.sh
python3 -B -m unittest discover -s tests -v
```
