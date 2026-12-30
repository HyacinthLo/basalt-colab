#!/bin/bash
# Fetches prebuilt patched Basalt sm_120 tarball (fast path) or builds from source on Colab G4.
# Supports BASALT_REF override (tag / branch / commit SHA) to test upstream Basalt commits.
set -uo pipefail
R=/content/res; V=/content/vm; S=/content/src/basalt; D=/content/basalt
st() { echo "$(date +%T) $*" >> $R/build.txt; }
mkdir -p $R /content/src $D
st "basalt build start"

eval "$(python3 - "$V/manifest.json" <<'EOF'
import json, shlex, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
vals = {
    "BASALT_REPO": m.get("basalt_repo", ""),
    "PIN_TAG": m.get("basalt_ref") or m.get("basalt_tag", ""),
    "PIN_COMMIT": m.get("basalt_commit", ""),
    "BASALT_MODELS": m.get("basalt_models") or "deepseek41,mistral5",
    "MANIFEST_PREBUILT_URL": m.get("prebuilt_url", ""),
    "MANIFEST_PREBUILT_SHA": m.get("prebuilt_sha256", ""),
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
    if git -C "$S" fetch -q origin "$PIN_COMMIT" 2>/dev/null && git -C "$S" checkout -q "$PIN_COMMIT" 2>/dev/null; then
      :
    else
      st "basalt commit mismatch $(git -C "$S" rev-parse HEAD) FAILED"; exit 1
    fi
  fi
elif [ -n "${BASALT_REF:-}" ]; then
  st "custom BASALT_REF=$BASALT_REF -> $(git -C "$S" rev-parse --short HEAD)"
fi

python3 "$V/patch_basalt.py" "$S" >> "$R/build.txt" 2>&1 || { st "basalt patch FAILED ($(tail -1 "$R/build.txt" 2>/dev/null))"; exit 1; }

PREBUILT_OK=0
if [ -n "$PREBUILT_URL" ] && [ -z "${BASALT_REF:-}" ]; then
  mkdir -p "$S/bin"
  ARCHIVE="$R/prebuilt.pkg"
  if curl -sfL --retry 2 --max-time 120 -o "$ARCHIVE" "$PREBUILT_URL" \
    && { [ -z "$PREBUILT_SHA" ] || sha256sum "$ARCHIVE" | grep -qiE "^${PREBUILT_SHA}[[:space:]]"; }; then
    if tar -tzf "$ARCHIVE" >/dev/null 2>&1; then
      tar -xzf "$ARCHIVE" -C "$D"
      [ -f "$D/bin/basalt" ] && mv -f "$D/bin/basalt" "$S/bin/basalt"
    fi
    rm -f "$ARCHIVE"
    if [ -f "$S/bin/basalt" ] && chmod +x "$S/bin/basalt" \
      && "$S/bin/basalt" --help >/dev/null 2>&1 \
      && grep -a -q "BASALT_ENGRAM_MMAP" "$S/bin/basalt" \
      && grep -a -q "BASALT_ENGRAM_CACHE_MIB" "$S/bin/basalt" \
      && grep -a -q "BASALT_ENGRAM_LAZY_OPEN" "$S/bin/basalt" \
      && grep -a -q "BASALT_ENGRAM_INFLIGHT" "$S/bin/basalt"; then
      PREBUILT_OK=1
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
  command -v cmake > /dev/null || pip install -q cmake > "$R/build_cmake.log" 2>&1
  for cand in /usr/local/cuda-13.2/bin /usr/local/cuda-13.1/bin /usr/local/cuda-13.0/bin /usr/local/cuda/bin; do
    [ -x "$cand/nvcc" ] && { export PATH="$cand:$PATH"; break; }
  done
  GEN_ARGS=()
  command -v ninja >/dev/null 2>&1 && GEN_ARGS=(-G Ninja)
  CMAKE_MODELS="${BASALT_MODELS//,/;}"
  cmake -S "$S" -B "$S/build" "${GEN_ARGS[@]}" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
    "-DBASALT_MODELS=$CMAKE_MODELS" -DBUILD_TESTING=OFF \
    > "$R/build_cmake.log" 2>&1 || { st "basalt cmake FAILED: $(tail -3 "$R/build_cmake.log" | tr '\n' ' ')"; exit 1; }
  JOBS=$(nproc); [ "$JOBS" -gt 24 ] && JOBS=24
  nice -n 5 cmake --build "$S/build" -j "$JOBS" --target basalt \
    > "$R/build_make.log" 2>&1 || { st "basalt make FAILED: $(grep -m3 -i error "$R/build_make.log" | tr '\n' ' ')"; exit 1; }
fi

PYDEPS=/mnt/ram/pydeps
MISSING_REQ=$R/missing_req.txt
PYTHONPATH="$PYDEPS${PYTHONPATH:+:$PYTHONPATH}" python3 - "$S/uv.lock" "$MISSING_REQ" <<'EOF'
import importlib.metadata, sys, tomllib
from pathlib import Path

lock_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])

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

out_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
EOF
if [ -s "$MISSING_REQ" ]; then
  if mountpoint -q /mnt/ram 2>/dev/null; then
    mkdir -p "$PYDEPS" /mnt/ram/tmp
    TMPDIR=/mnt/ram/tmp pip install -q --no-cache-dir --no-deps --upgrade --target "$PYDEPS" -r "$MISSING_REQ" > "$R/build_pip.log" 2>&1 \
      || pip install -q --no-deps --upgrade -r "$MISSING_REQ" > "$R/build_pip.log" 2>&1 \
      || pip install -q --upgrade -r "$MISSING_REQ" > "$R/build_pip.log" 2>&1 \
      || { st "basalt pip FAILED"; exit 1; }
    rm -rf /mnt/ram/tmp
  else
    pip install -q --no-deps --upgrade -r "$MISSING_REQ" > "$R/build_pip.log" 2>&1 \
      || pip install -q --upgrade -r "$MISSING_REQ" > "$R/build_pip.log" 2>&1 \
      || { st "basalt pip FAILED"; exit 1; }
  fi
fi

# Reuse CI-prebuilt abliterate binary (avoid broken mtime -nt check against 2020-01-01 reproducible tar mtime).
# Only recompile if missing, or if abliterate.c.sha256 exists and mismatches local abliterate.c.
if [ -f "$V/abliterate.c" ]; then
  ABLIT_SRC_SHA=$(sha256sum "$V/abliterate.c" | awk '{print $1}')
  NEED_ABLIT_BUILD=0
  if [ ! -x "$D/abliterate" ]; then
    NEED_ABLIT_BUILD=1
  elif [ -f "$D/abliterate.c.sha256" ]; then
    [ "$(cat "$D/abliterate.c.sha256" 2>/dev/null)" != "$ABLIT_SRC_SHA" ] && NEED_ABLIT_BUILD=1
  elif [ "$PREBUILT_OK" != 1 ]; then
    NEED_ABLIT_BUILD=1
  fi
  if [ "$NEED_ABLIT_BUILD" = 1 ]; then
    gcc -O3 -Wall -Wextra -Werror -fopenmp -DABLITERATE_STANDALONE "$V/abliterate.c" -lm -o "$D/abliterate" \
      >> "$R/build.txt" 2>&1 || { st "standalone abliterate build FAILED"; exit 1; }
    printf '%s\n' "$ABLIT_SRC_SHA" > "$D/abliterate.c.sha256"
  fi
fi

# Only compile engram_transcode when streaming Engram transcode is active (skip on mistral5-flash & ud-iq1_m).
if [ -n "${ENGRAM_TRANSCODE_MODE:-}" ] && [ -f "$V/engram_transcode.c" ]; then
  TC_SRC_SHA=$(sha256sum "$V/engram_transcode.c" | awk '{print $1}')
  if [ ! -x "$D/engram_transcode" ] || [ "$(cat "$D/engram_transcode.c.sha256" 2>/dev/null)" != "$TC_SRC_SHA" ]; then
    gcc -O3 -march=native -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror "$V/engram_transcode.c" -lm -o "$D/engram_transcode" \
      >> "$R/build.txt" 2>&1 \
      || gcc -O3 -Wall -Wextra -Werror "$V/engram_transcode.c" -lm -o "$D/engram_transcode" \
      >> "$R/build.txt" 2>&1 \
      || { st "standalone engram_transcode build FAILED"; exit 1; }
    printf '%s\n' "$TC_SRC_SHA" > "$D/engram_transcode.c.sha256"
  fi
fi
st "basalt build done"
