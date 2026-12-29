#!/bin/bash
# Fetches prebuilt patched Basalt sm_120 tarball (fast path) or builds from source on Colab G4.
# Supports BASALT_REF override (tag / branch / commit SHA) to test upstream Basalt commits.
set -uo pipefail
R=/content/res; V=/content/vm; S=/content/src/basalt; D=/content/basalt
st() { echo "$(date +%T) $*" >> $R/build.txt; }
mkdir -p $R /content/src $D
st "basalt build start"

MODEL_FAMILY="${MODEL_FAMILY:-deepseek41}"

eval "$(python3 - "$V/manifest.json" "$MODEL_FAMILY" <<'EOF'
import json, shlex, sys
m = json.load(open(sys.argv[1]))
fam = sys.argv[2].strip().lower()
ms = (m.get("models") or {}).get(fam) if fam != "deepseek41" else None
ms = ms or {}
vals = {
    "BASALT_REPO": ms.get("basalt_repo") or m.get("basalt_repo", ""),
    "PIN_TAG": ms.get("basalt_ref") or m.get("basalt_ref") or m.get("basalt_tag", ""),
    "PIN_COMMIT": ms["basalt_commit"] if "basalt_commit" in ms else m.get("basalt_commit", ""),
    "BASALT_MODELS": ms.get("basalt_models") or m.get("basalt_models") or "deepseek41,mistral5",
    "ZERO_PATCH": "1" if ms.get("zero_patch") else "0",
    "MANIFEST_PREBUILT_URL": ms["prebuilt_url"] if "prebuilt_url" in ms else m.get("prebuilt_url", ""),
    "MANIFEST_PREBUILT_SHA": ms["prebuilt_sha256"] if "prebuilt_sha256" in ms else m.get("prebuilt_sha256", ""),
}
for env_k, val in vals.items():
    print(f"{env_k}={shlex.quote(str(val))}")
EOF
)"

REF="${BASALT_REF:-$PIN_TAG}"
PREBUILT_URL="${BASALT_PREBUILT_URL:-}"
PREBUILT_SHA="${BASALT_PREBUILT_SHA256:-}"
# Use manifest prebuilt tarball only when running pinned version (no BASALT_REF override)
if [ -z "${BASALT_REF:-}" ] && [ -z "$PREBUILT_URL" ] && [ -n "$MANIFEST_PREBUILT_URL" ]; then
  PREBUILT_URL="$MANIFEST_PREBUILT_URL"
  PREBUILT_SHA="$MANIFEST_PREBUILT_SHA"
fi

if [ ! -d "$S/.git" ]; then
  if git clone -q --depth 1 --branch "$REF" "$BASALT_REPO" "$S" 2>/dev/null; then
    :
  else
    git clone -q --filter=blob:none --no-checkout "$BASALT_REPO" "$S" \
      && { git -C "$S" fetch -q --depth 1 origin "$REF" || git -C "$S" fetch -q origin "$REF"; } \
      && git -C "$S" checkout -q FETCH_HEAD \
      || { st "basalt clone FAILED (ref=$REF)"; exit 1; }
  fi
fi

if [ -z "${BASALT_REF:-}" ] && [ -n "$PIN_COMMIT" ]; then
  if [ "$(git -C "$S" rev-parse HEAD)" != "$PIN_COMMIT" ]; then
    # PR head refs can move; try fetching the pinned commit directly before failing
    if git -C "$S" fetch -q origin "$PIN_COMMIT" 2>/dev/null && git -C "$S" checkout -q "$PIN_COMMIT" 2>/dev/null; then
      :
    else
      st "basalt commit mismatch $(git -C $S rev-parse HEAD) FAILED"; exit 1
    fi
  fi
elif [ -n "${BASALT_REF:-}" ]; then
  st "custom BASALT_REF=$BASALT_REF -> $(git -C "$S" rev-parse --short HEAD)"
fi

if [ "$ZERO_PATCH" != "1" ]; then
  python3 $V/patch_basalt.py "$S" >> $R/build.txt 2>&1 || { st "basalt patch FAILED ($(tail -1 $R/build.txt 2>/dev/null))"; exit 1; }
else
  st "zero-patch upstream build (model=$MODEL_FAMILY models=$BASALT_MODELS)"
fi

if [ -n "$PREBUILT_URL" ] && [ -z "${BASALT_REF:-}" ]; then
  mkdir -p "$S/bin"
  ARCHIVE="$R/prebuilt.pkg"
  if curl -sfL --retry 2 --max-time 120 -o "$ARCHIVE" "$PREBUILT_URL" \
    && { [ -z "$PREBUILT_SHA" ] || sha256sum "$ARCHIVE" | grep -q "^$PREBUILT_SHA"; }; then
    if tar -tzf "$ARCHIVE" >/dev/null 2>&1; then
      tar -xzf "$ARCHIVE" -C "$D"
      [ -f "$D/basalt" ] && mv -f "$D/basalt" "$S/bin/basalt"
      [ -f "$D/bin/basalt" ] && mv -f "$D/bin/basalt" "$S/bin/basalt"
      for extra_bin in basalt-vision basalt-bench; do
        if [ -f "$D/bin/$extra_bin" ]; then
          mv -f "$D/bin/$extra_bin" "$S/bin/$extra_bin"
          chmod +x "$S/bin/$extra_bin"
        fi
      done
    else
      mv -f "$ARCHIVE" "$S/bin/basalt"
    fi
    rm -f "$ARCHIVE"
    if [ -f "$S/bin/basalt" ] && chmod +x "$S/bin/basalt" \
      && "$S/bin/basalt" --help >/dev/null 2>&1 \
      && { [ "$ZERO_PATCH" = "1" ] || (
        grep -a -q "BASALT_ENGRAM_TAIL_FILE" "$S/bin/basalt" \
        && grep -a -q "BASALT_ENGRAM_MMAP" "$S/bin/basalt" \
        && grep -a -q "BASALT_ENGRAM_CACHE_MIB" "$S/bin/basalt" \
        && grep -a -q "BASALT_ENGRAM_LAZY_OPEN" "$S/bin/basalt" \
        && grep -a -q "BASALT_ENGRAM_INFLIGHT" "$S/bin/basalt" \
        && { [ -z "${BASALT_WAVE_FETCH_CMD:-}" ] || grep -a -q "BASALT_WAVE_FETCH_CMD" "$S/bin/basalt"; }
      ); }; then
      st "basalt prebuilt binary ready"
    else
      rm -f "$S/bin/basalt"
      st "basalt prebuilt binary unusable or missing required $PIN_TAG patches, falling back to source build"
    fi
  else
    rm -f "$ARCHIVE"
    st "basalt prebuilt unavailable, falling back to source build"
  fi
fi

if [ ! -x "$S/bin/basalt" ]; then
  command -v cmake > /dev/null || pip install -q cmake > $R/build_cmake.log 2>&1
  for cand in /usr/local/cuda-13.2/bin /usr/local/cuda-13.1/bin /usr/local/cuda-13.0/bin /usr/local/cuda/bin; do
    [ -x "$cand/nvcc" ] && { export PATH="$cand:$PATH"; break; }
  done
  GEN_ARGS=()
  command -v ninja >/dev/null 2>&1 && GEN_ARGS=(-G Ninja)
  CMAKE_MODELS="${BASALT_MODELS//,/;}"
  cmake -S "$S" -B "$S/build" "${GEN_ARGS[@]}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
    "-DBASALT_MODELS=$CMAKE_MODELS" -DBUILD_TESTING=OFF \
    > $R/build_cmake.log 2>&1 || { st "basalt cmake FAILED: $(tail -3 $R/build_cmake.log | tr '\n' ' ')"; exit 1; }
  JOBS=$(nproc); [ "$JOBS" -gt 24 ] && JOBS=24
  nice -n 5 cmake --build "$S/build" -j "$JOBS" --target basalt \
    > $R/build_make.log 2>&1 || { st "basalt make FAILED: $(grep -m3 -i error $R/build_make.log | tr '\n' ' ')"; exit 1; }
fi

PYDEPS=/mnt/ram/pydeps
MISSING_REQ=$R/missing_req.txt
PYTHONPATH="$PYDEPS${PYTHONPATH:+:$PYTHONPATH}" python3 - "$S/uv.lock" "$S/pyproject.toml" "$S/requirements.txt" "$MISSING_REQ" <<'EOF'
import importlib.metadata, importlib.util, re, sys, tomllib
from pathlib import Path

lock_path, pyproject_path, req_path, out_path = (Path(sys.argv[i]) for i in (1, 2, 3, 4))

def installed_ver(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

lines: list[str] = []
if lock_path.is_file():
    # Basalt v0.8.0+ serve/doctor.py enforces exact version parity against uv.lock for every project dep
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    packages = lock.get("package", [])
    versions = {p["name"]: str(p.get("version", "")) for p in packages if "name" in p}
    project = next((p for p in packages if (p.get("source") or {}).get("virtual") == "."), None)
    if project is not None:
        for dep in project.get("dependencies", []):
            name = str(dep.get("name", "")).strip()
            ver = versions.get(name, "")
            if not name:
                continue
            have = installed_ver(name)
            if have is None or (ver and have != ver):
                lines.append(f"{name}=={ver}" if ver else name)
else:
    pkgs = [
        ("numpy", "numpy"),
        ("jinja2", "jinja2"),
        ("markupsafe", "markupsafe"),
        ("regex", "regex"),
        ("PIL", "pillow"),
        ("psutil", "psutil"),
        ("pypdf", "pypdf"),
    ]
    missing = [pip_name for mod, pip_name in pkgs if importlib.util.find_spec(mod) is None]
    if missing:
        pinned: dict[str, list[str]] = {}
        raw_specs: list[str] = []
        if pyproject_path.is_file():
            proj = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("project", {})
            raw_specs = [str(s) for s in proj.get("dependencies", []) if str(s).strip()]
        elif req_path.is_file():
            raw_specs = req_path.read_text(encoding="utf-8").splitlines()
        for raw in raw_specs:
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            m = re.match(r"^([A-Za-z0-9_.-]+)", line)
            if m:
                pinned.setdefault(m.group(1).lower().replace("_", "-"), []).append(line)
        for name in missing:
            lines.extend(pinned.get(name.lower().replace("_", "-"), [name]))

out_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
EOF
if [ -s "$MISSING_REQ" ]; then
  if [ -d /mnt/ram ]; then
    mkdir -p "$PYDEPS" /mnt/ram/tmp
    TMPDIR=/mnt/ram/tmp pip install -q --no-cache-dir --no-deps --upgrade --target "$PYDEPS" -r "$MISSING_REQ" > $R/build_pip.log 2>&1 \
      || pip install -q --no-deps --upgrade -r "$MISSING_REQ" > $R/build_pip.log 2>&1 \
      || pip install -q --upgrade -r "$MISSING_REQ" > $R/build_pip.log 2>&1 \
      || { st "basalt pip FAILED"; exit 1; }
    rm -rf /mnt/ram/tmp
  else
    pip install -q --no-deps --upgrade -r "$MISSING_REQ" > $R/build_pip.log 2>&1 || pip install -q --upgrade -r "$MISSING_REQ" > $R/build_pip.log 2>&1 || { st "basalt pip FAILED"; exit 1; }
  fi
fi

if [ -f "$V/abliterate.c" ] && { [ ! -x "$D/abliterate" ] || { command -v gcc >/dev/null 2>&1 && [ "$V/abliterate.c" -nt "$D/abliterate" ]; }; }; then
  gcc -O3 -fopenmp -DABLITERATE_STANDALONE "$V/abliterate.c" -lm -o "$D/abliterate" \
    >> $R/build.txt 2>&1 || { st "standalone abliterate build FAILED"; exit 1; }
fi
if [ -f "$V/engram_transcode.c" ] && { [ ! -x "$D/engram_transcode" ] || { command -v gcc >/dev/null 2>&1 && [ "$V/engram_transcode.c" -nt "$D/engram_transcode" ]; }; }; then
  gcc -O3 -march=native -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror "$V/engram_transcode.c" -lm -o "$D/engram_transcode" \
    >> $R/build.txt 2>&1 \
    || gcc -O3 -Wall -Wextra -Werror "$V/engram_transcode.c" -lm -o "$D/engram_transcode" \
    >> $R/build.txt 2>&1 \
    || { st "standalone engram_transcode build FAILED"; exit 1; }
fi
st "basalt build done"
