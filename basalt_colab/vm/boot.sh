#!/bin/bash
# Cold start on Colab G4 using Basalt v0.12.0 (DeepSeek-V4.1-Flash & Mistral 5 Flash):
#   0. Stage 0: probe for fast local NVMe scratch (>600 MiB/s synced write, >=120 GiB free); fallback /content
#   1. DeepSeek-V4.1-Flash: inspect 64 KiB .basalt header -> plan ram+ram / ram+hybrid, parallel fetch/build/abliteration,
#      punch-on-read /v1/load, finalize RAM Engram windows, warmup, gate.py
#   2. Mistral 5 Flash: adaptive nvme-direct / ld_preload dual-stream vfile (~27 MiB metadata + 1.90 GiB RAM overlay)
#      in parallel with unified Basalt build + abliteration edit fetch, in-place MXFP8+BF16 abliteration on GGUF target,
#      Basalt serve with default Host RAM KV (--kv-resident host), /v1/load, warmup, gate.py
set -uo pipefail
: "${CTX:?}"
export PORT=18081 UNCENSOR=${UNCENSOR:-1} UNCENSOR_SCALE=${UNCENSOR_SCALE:-1.0} WORKERS=${WORKERS:-96}
export MAX_RUNNING=${MAX_RUNNING:-0} KV_TYPE=${KV_TYPE:-fp8} KV_RESIDENT=${KV_RESIDENT:-auto} VISION_MODE=${VISION_MODE:-dynamic}
export SPEC_MAX=${SPEC_MAX:-6} DRAFT_EXPERTS=${DRAFT_EXPERTS:-32}
export VRAM_RESERVE=${VRAM_RESERVE:-450} RAM_BUDGET=${RAM_BUDGET:-0}
export ROUTING_MODE=${ROUTING_MODE:-exact} POOL_WORKERS=${POOL_WORKERS:-0} ENGRAM_CACHE_MIB=${ENGRAM_CACHE_MIB:-4096}
export ENGRAM_INFLIGHT=${ENGRAM_INFLIGHT:-256}
export CONV_CACHE_MIB=${CONV_CACHE_MIB:-32768}
export MODEL_FAMILY=${MODEL_FAMILY:-deepseek41}
export MODEL_QUANT=${MODEL_QUANT:-stq-1.75}
export MODEL_ALIAS=${MODEL_ALIAS:-DeepSeek-V4.1-Flash-1214-STQ-1.75}
export MODEL_URL=${MODEL_URL:-}
[ -s /content/secrets/hf_hdr ] && export HF_HDR=/content/secrets/hf_hdr
R=/content/res; V=/content/vm; D=/content/basalt
mkdir -p "$R" /mnt/ram /content/patch "$D"
rm -f "$R/READY" "$R/header.bin" "$R/meta.json"
# Truncate timeline at boot start so warm restarts are never poisoned by prior FAILED lines
: > "$R/timeline.txt"

PID_RAM_GUARD=""
cleanup_boot() {
  [ -n "$PID_RAM_GUARD" ] && kill "$PID_RAM_GUARD" 2>/dev/null || true
}
trap cleanup_boot EXIT

T0=$(date +%s)
export BOOT_T0="$T0"
st() { echo "$(( $(date +%s) - T0 ))s $(date +%T) $*" >> "$R/timeline.txt"; }
seen() { grep -qE "$1" "$R/timeline.txt"; }
hdr() { echo "Authorization: Bearer $(cat /content/secrets/key)"; }

# Read pinned URLs & SHA-256 from symmetric models->packs manifest.json
eval "$(python3 "$V/_basalt_pack.py" manifest-env "$V/manifest.json" --family "$MODEL_FAMILY" --quant "$MODEL_QUANT")"

[ -n "$MODEL_URL" ] || MODEL_URL="$MANIFEST_PACK_URL"
if [ -z "$MODEL_URL" ]; then
  st "MODEL_URL missing for model=$MODEL_FAMILY quant=$MODEL_QUANT FAILED"
  exit 1
fi

st "boot start engine=basalt family=$MODEL_FAMILY quant=$MODEL_QUANT model=$MODEL_ALIAS ref=${BASALT_REF:-pinned} ctx=$CTX max_running=$MAX_RUNNING kv=$KV_TYPE kv_resident=$KV_RESIDENT vision=$VISION_MODE route=$ROUTING_MODE vram_res=$VRAM_RESERVE uncensored=$UNCENSOR scale=$UNCENSOR_SCALE"

# Shared helpers for server readiness, warmup, gate, and VM-side hard-cap backstop
wait_server_health() {
  for _ in $(seq 1 120); do
    curl -sf -o /dev/null -H "$(hdr)" "http://127.0.0.1:$PORT/health" && { st "basalt http ready"; return 0; }
    if [ ! -s "$R/server.pid" ] || [ ! -d "/proc/$(cat "$R/server.pid")" ]; then
      st "server died ($(tail -5 "$R/server.log" 2>/dev/null | tr '\n' ' '))"
      return 1
    fi
    sleep 0.5
  done
  st "basalt http health timeout FAILED ($(tail -5 "$R/server.log" 2>/dev/null | tr '\n' ' '))"
  return 1
}

run_warmup_and_gate() {
  local warmup_body
  warmup_body=$(python3 -c 'import json, os; print(json.dumps({"model": os.environ["MODEL_ALIAS"], "messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 8, "temperature": 0, "reasoning_effort": "low"}))')
  curl -sf --max-time 180 -H "$(hdr)" "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$warmup_body" \
    > "$R/warmup.json" && st "first token (warmup done)" || { st "warmup FAILED"; exit 1; }

  setsid nohup python3 "$V/gate.py" 18080 "$PORT" > "$R/gate.log" 2>&1 < /dev/null &
  for _ in $(seq 1 50); do grep -q "gate open" "$R/gate.log" 2>/dev/null && break; sleep 0.1; done
  if grep -q "gate open" "$R/gate.log"; then
    st "gate open 18080"
  else
    st "gate FAILED"
    exit 1
  fi

  # VM-side hard-cap backstop if the local host sleeps or loses power
  if [ -n "${MAX_HOURS:-}" ]; then
    local cap_s
    cap_s=$(python3 -c 'import os; print(max(600, int(float(os.environ["MAX_HOURS"]) * 3600) + 300))' 2>/dev/null || echo 21900)
    setsid bash -c "sleep $cap_s; pkill -f '[g]ate.py' || true; kill \$(cat $R/server.pid 2>/dev/null) 2>/dev/null || true; rm -rf /content/secrets" > /dev/null 2>&1 < /dev/null &
  fi
}

fetch_abliteration_bg() {
  { [ -n "${ABLIT_SHA:-}" ] \
    && curl -sfL --retry 5 ${HF_HDR:+-H @$HF_HDR} -o /content/patch/abliteration-edit.npz "$ABLIT_URL" \
    && sha256sum /content/patch/abliteration-edit.npz | grep -qiE "^${ABLIT_SHA}[[:space:]]" \
    && st "abliteration edit fetched" || st "abliteration edit FAILED"; } &
}

# Stage 0: Probe for fast local NVMe scratch mount (>600 MiB/s synced write, >=120 GiB free); fallback to /content
SSD_DIR=/content
if [ -n "${BASALT_SSD_DIR:-}" ]; then
  SSD_DIR="$BASALT_SSD_DIR"
  mkdir -p "$SSD_DIR"
else
  while read -r dev mnt fstype _; do
    case "$mnt" in
      /|/boot*|/content|/mnt/ram|/proc*|/sys*|/dev*|/run*|/tmp) continue ;;
    esac
    case "$fstype" in
      ext4|xfs|btrfs) ;;
      *) continue ;;
    esac
    [ -w "$mnt" ] || continue
    avail_g=$(df -BG --output=avail "$mnt" 2>/dev/null | tail -1 | tr -dc '0-9')
    [ "${avail_g:-0}" -ge 120 ] || continue
    probe="$mnt/.basalt_io_probe.$$"
    w_mibs=$(python3 "$V/_basalt_pack.py" io-probe "$probe")
    if [ "${w_mibs:-0}" -gt 600 ]; then
      SSD_DIR="$mnt/basalt_scratch"
      mkdir -p "$SSD_DIR"
      st "stage0: selected fast local scratch $SSD_DIR (dev=$dev fs=$fstype free=${avail_g}GiB write=${w_mibs}MiB/s)"
      break
    fi
  done < /proc/mounts
fi
export SSD_DIR
export CONV_CACHE_DIR="${CONV_CACHE_DIR:-$SSD_DIR/conv_cache}"

# Compile persistent Keep-Alive C fetcher (+ in-process Q6_K transcoder) once (~0.25s) before parallel downloads.
ensure_pfetch_c() {
  [ -f "$V/pfetch_c.c" ] || return 0
  local src_sha
  src_sha=$(cat "$V/pfetch_c.c" "$V/engram_transcode_core.h" 2>/dev/null | sha256sum | awk '{print $1}')
  if [ ! -x "$D/pfetch_c" ] || [ "$(cat "$D/pfetch_c.sha256" 2>/dev/null)" != "$src_sha" ]; then
    if gcc -O3 -march=native -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror "$V/pfetch_c.c" -ldl -lpthread -lm -o "$D/pfetch_c.tmp.$$" 2>"$R/pfetch_build.log" \
      || gcc -O3 -Wall -Wextra -Werror "$V/pfetch_c.c" -ldl -lpthread -lm -o "$D/pfetch_c.tmp.$$" 2>>"$R/pfetch_build.log"; then
      mv -f "$D/pfetch_c.tmp.$$" "$D/pfetch_c"
      printf '%s\n' "$src_sha" > "$D/pfetch_c.sha256"
    else
      rm -f "$D/pfetch_c.tmp.$$"
      return 0
    fi
  fi
  export PFETCH_C_BIN="$D/pfetch_c"
}
ensure_pfetch_c

# Mainline Mistral 5 Flash 422B path (adaptive NVMe / zero-disk LD_PRELOAD vfile stream + compact RAM abliteration overlay + Host RAM KV)
if [ "$MODEL_FAMILY" = "mistral5" ]; then
  TMPFS_GIB=$(awk '/MemTotal/ {print int($2/1048576) - 6}' /proc/meminfo)
  mountpoint -q /mnt/ram || mount -t tmpfs -o size=${TMPFS_GIB}G tmpfs /mnt/ram
  STAGE_WORK="$SSD_DIR/stage_flash"
  mkdir -p "$STAGE_WORK"
  ABLIT_MARKER="$STAGE_WORK/.abliterated"
  ABLIT_INPROG="$STAGE_WORK/.abliterating"
  SKIP_STAGE_SHA=0
  NEED_ABLIT=0
  if [ "$UNCENSOR" = 1 ] && [ -n "${ABLIT_URL:-}" ]; then
    NEED_ABLIT=1
  fi
  # Reconcile prior in-place abliteration state on warm re-runs (never double-abliterate or reuse dirty weights)
  eval "$(python3 "$V/_basalt_pack.py" ablit-check "$ABLIT_INPROG" "$ABLIT_MARKER" "$NEED_ABLIT" "$UNCENSOR_SCALE" "$ABLIT_SHA" "$MODEL_URL")"

  { bash "$V/build.sh" > "$R/basalt_build.log" 2>&1 && st "basalt built" || st "basalt build FAILED ($(tail -1 "$R/build.txt" 2>/dev/null))"; } &
  PID_BUILD=$!
  if [ "$NEED_ABLIT" = 1 ]; then
    fetch_abliteration_bg
    wait "$!"
    seen FAILED && { wait "$PID_BUILD" 2>/dev/null || true; st "mistral5 abliteration fetch FAILED, stopping"; exit 1; }
  fi
  PACK_FILENAME=$(python3 -c 'import os, urllib.parse; p = os.path.basename(urllib.parse.urlsplit(os.environ["MODEL_URL"]).path); print(p if p.endswith(".basalt") else "Mistral-5-Flash-Preview-MXFP4.basalt")')
  STAGE_EXTRA_ARGS=()
  [ "$SKIP_STAGE_SHA" = 1 ] && STAGE_EXTRA_ARGS+=(--skip-sha256)
  if [ "$NEED_ABLIT" = 1 ] && [ -f /content/patch/abliteration-edit.npz ]; then
    STAGE_EXTRA_ARGS+=(--ablit-npz /content/patch/abliteration-edit.npz --ablit-scale "$UNCENSOR_SCALE" --ram-dir /mnt/ram/stage_flash)
  fi
  { python3 "$V/stage_flash.py" \
      --url "$MODEL_URL" \
      --work-dir "$STAGE_WORK" \
      --filename "$PACK_FILENAME" \
      --tier auto \
      --subconns 4 \
      --conns "$WORKERS" \
      ${HF_HDR:+--auth-file "$HF_HDR"} \
      "${STAGE_EXTRA_ARGS[@]}" \
      --vfile-src "$V/basalt_vfile.c" \
      > "$R/fetch.log" 2>&1 \
    && st "flash staged ($STAGE_WORK)" || st "flash stage FAILED ($(tail -3 "$R/fetch.log" 2>/dev/null | tr '\n' ' '))"; } &
  PID_STAGE=$!
  wait "$PID_BUILD" "$PID_STAGE"
  seen FAILED && { st "mistral5 fetch/build FAILED, stopping"; exit 1; }
  # shellcheck source=/dev/null
  source "$STAGE_WORK/stage_env.sh"
  export MODEL_PATH="$FLASH_PACK_PATH"
  export FLASH_LD_PRELOAD FLASH_VFILE_CONFIG
  st "storage plan mode=${FLASH_STAGE_TIER:-ld_preload} family=mistral5 kv_resident=$KV_RESIDENT ssd_dir=$SSD_DIR"

  if [ "$NEED_ABLIT" = 1 ]; then
    printf '%s\n' "$FLASH_GGUF_TARGET_PATH" > "$ABLIT_INPROG"
    ABLIT_CMD=(
      python3 -I "$V/abliterate_basalt.py" "$FLASH_PACK_PATH" /content/patch/abliteration-edit.npz "$D/abliterate"
      --header-file "$FLASH_HEADER_PATH"
      --scale "$UNCENSOR_SCALE"
    )
    if [ -n "${FLASH_ABLIT_MANIFEST:-}" ] && [ -f "${FLASH_ABLIT_MANIFEST}" ]; then
      ABLIT_CMD+=(
        --meta-file "$FLASH_META_PATH"
        --meta-base-offset "${FLASH_META_BASE_OFFSET:-0}"
        --overlay-manifest "$FLASH_ABLIT_MANIFEST"
      )
    else
      ABLIT_CMD+=(
        --data-file "$FLASH_GGUF_TARGET_PATH"
        --data-base-offset "${FLASH_GGUF_BASE_OFFSET:-0}"
      )
    fi
    if "${ABLIT_CMD[@]}" > "$R/patch.log" 2>&1; then
      python3 "$V/_basalt_pack.py" ablit-mark "$ABLIT_MARKER" "$FLASH_GGUF_TARGET_PATH" "$UNCENSOR_SCALE" "$ABLIT_SHA" "$MODEL_URL" "${FLASH_STAGE_TIER:-ld_preload}"
      rm -f "$ABLIT_INPROG"
      st "abliteration applied (scale=$UNCENSOR_SCALE)"
    else
      rm -f "$FLASH_GGUF_TARGET_PATH" "$ABLIT_INPROG" "$ABLIT_MARKER"
      st "abliteration FAILED ($(tail -1 "$R/patch.log" 2>/dev/null))"
      exit 1
    fi
  elif [ "$UNCENSOR" = 1 ] && [ "$SKIP_STAGE_SHA" = 1 ]; then
    st "abliteration already applied (scale=$UNCENSOR_SCALE)"
  fi

  bash "$V/serve.sh"
  st "server started"
  wait_server_health || exit 1

  LOAD_BODY=$(python3 -c 'import json, os; print(json.dumps({"model": os.environ["MODEL_ALIAS"]}))')
  curl -sf --max-time 1800 -X POST -H "$(hdr)" -H "Content-Type: application/json" -d "$LOAD_BODY" \
    "http://127.0.0.1:$PORT/v1/load" > "$R/load.json" 2>&1 && st "weights loaded" || {
      st "weights load FAILED ($(tail -5 "$R/server.log" 2>/dev/null | tr '\n' ' '))"; exit 1;
    }

  VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  if [ "${VRAM:-0}" -lt 60000 ]; then
    st "GUARD: VRAM ${VRAM} MiB after /load FAILED"; exit 1
  fi
  # Immediately reclaim compact RAM abliteration overlay pages even while basalt holds the fd open
  if [ -n "${FLASH_OVERLAY_PATH:-}" ] && [ -f "$FLASH_OVERLAY_PATH" ]; then
    OV_SZ=$(stat -c '%s' "$FLASH_OVERLAY_PATH" 2>/dev/null || echo 0)
    [ "${OV_SZ:-0}" -gt 0 ] && { fallocate -p -o 0 -l "$OV_SZ" "$FLASH_OVERLAY_PATH" 2>/dev/null || truncate -s 0 "$FLASH_OVERLAY_PATH" 2>/dev/null || true; }
    rm -f "$FLASH_OVERLAY_PATH"
  fi
  st "pin: VRAM ${VRAM} MiB, tier=${FLASH_STAGE_TIER:-ld_preload}"
  free -b > "$R/free_after_engram.txt"
  touch "$R/READY"
  run_warmup_and_gate
  exit 0
fi

export RAM_GIB=$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo)
TMPFS_GIB=$(awk '/MemTotal/ {print int($2/1048576) - 6}' /proc/meminfo)
DISK_FREE_GIB=$(df -BG --output=avail "$SSD_DIR" | tail -1 | tr -dc '0-9')
VRAM_GIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{printf "%.1f", ($1>0?$1:98304)/1024}')
VRAM_GIB=${VRAM_GIB:-96.0}
mountpoint -q /mnt/ram || mount -t tmpfs -o size=${TMPFS_GIB}G tmpfs /mnt/ram

# Inspect remote 64 KiB .basalt header once (cached to $R/header.bin + $R/meta.json) and plan storage
PLAN_OUT=$(python3 "$V/basalt_jobs.py" --plan --quant "$MODEL_QUANT" --url "$MODEL_URL" \
  --header-cache "$R/header.bin" --meta-cache "$R/meta.json" \
  --ssd-dir "$SSD_DIR" --ram-total-gib "$RAM_GIB" --disk-free-gib "$DISK_FREE_GIB" --vram-gib "$VRAM_GIB" \
  --ram-budget "$RAM_BUDGET" --ctx "$CTX" --max-running "$MAX_RUNNING" \
  --engram-transcode "${BASALT_ENGRAM_TRANSCODE:-auto}" 2> "$R/plan_err.txt") || {
  st "storage plan FAILED ($(tr '\n' ' ' < "$R/plan_err.txt"))"
  exit 1
}
eval "$PLAN_OUT"
ENG_SPLIT_DESC="${ENGRAM_GIB}GiB"
if [ -n "${ENGRAM_TRANSCODE_MODE:-}" ]; then
  ENG_SPLIT_DESC="${ENGRAM_GIB}GiB->${ENGRAM_DST_GIB}GiB(${ENGRAM_DST_TYPE} RAM)"
elif [ -n "${ENGRAM_TAIL_PATH:-}" ]; then
  ENG_SPLIT_DESC=$(python3 -c 'import os; h = int(os.environ["ENGRAM_HEAD_BYTES"]) / 1073741824; t = int(os.environ["ENGRAM_TAIL_BYTES"]) / 1073741824; print(f"{h:.1f}GiB-RAM+{t:.1f}GiB-SSD(lazy)")')
fi
st "storage plan mode=$STAGE_MODE bb=${BACKBONE_GIB}GiB eng=${ENG_SPLIT_DESC} ram_budget=${RAM_BUDGET}GiB parallel_tail=${PARALLEL_TAIL} ssd_dir=$SSD_DIR (vm ram=${RAM_GIB}GiB disk=${DISK_FREE_GIB}GiB vram=${VRAM_GIB}GiB)"

# Probe hole-punching on $SSD_DIR before downloading 200+ GiB in ssd+* modes
if [[ "$STAGE_MODE" == ssd+* ]]; then
  python3 "$V/basalt_jobs.py" --test-punch "$SSD_DIR" > "$R/punch_probe.txt" 2>&1 || {
    st "GUARD: $SSD_DIR does not support FALLOC_FL_PUNCH_HOLE ($(cat "$R/punch_probe.txt" 2>/dev/null)) FAILED"
    exit 1
  }
  st "punch probe $SSD_DIR ok"
fi

if [ -n "${ENGRAM_TAIL_PATH:-}" ]; then
  # Hybrid modes: allocate RowCache during /load, defer Engram mmap/open until post-/load real MemAvailable finalize
  export BASALT_ENGRAM_LAZY_OPEN=1
  export BASALT_ENGRAM_LAYOUT=/mnt/ram/engram_layout.txt
  rm -f "$BASALT_ENGRAM_LAYOUT" /mnt/ram/engram_*.bin "$R/j_basalt_eng_tail.json" "$R/j_basalt_eng_tail_extra.json"
  EST_RAM_AVAIL_GIB=$(RAM_GIB="$RAM_GIB" python3 -c 'import os; print(max(0.0, float(os.environ["RAM_GIB"]) - float(os.environ.get("RAM_NEEDED_GIB") or 0) - 11.5 - float(os.environ["ENGRAM_CACHE_MIB"]) / 1024.0))')
  PLAN_EXTRA_ARGS=(--engram-plan-out "$R/engram_plan.json" --est-ram-avail-gib "$EST_RAM_AVAIL_GIB")
  [ "${PARALLEL_TAIL:-0}" = 0 ] && PLAN_EXTRA_ARGS+=(--no-initial-ssd)
  python3 "$V/basalt_jobs.py" --quant "$MODEL_QUANT" --url "$MODEL_URL" \
    --header-cache "$R/header.bin" --meta-cache "$R/meta.json" \
    --backbone-dest "$MODEL_PATH" --backbone-jobs "$R/j_basalt_bb.json" \
    --engram-dest "$ENGRAM_PATH" --engram-jobs "$R/j_basalt_eng.json" \
    --engram-tail-dest "$ENGRAM_TAIL_PATH" --engram-head-bytes "${ENGRAM_HEAD_BYTES:-0}" \
    --engram-tail-jobs "$R/j_basalt_eng_tail.json" \
    --engram-size-out "$R/engram_size.txt" "${PLAN_EXTRA_ARGS[@]}" > "$R/fetch.log" 2>&1 || { st "basalt_jobs FAILED ($(tail -3 "$R/fetch.log" 2>/dev/null | tr '\n' ' '))"; exit 1; }
  ENGRAM_TOTAL_SIZE=$(cat "$R/engram_size.txt")
  truncate -s "$ENGRAM_TOTAL_SIZE" "$ENGRAM_TAIL_PATH"
else
  TC_JOB_ARGS=()
  if [ -n "${ENGRAM_TRANSCODE_MODE:-}" ]; then
    TC_JOB_ARGS=(--engram-transcode-mode "$ENGRAM_TRANSCODE_MODE" --engram-transcode-bin "$D/engram_transcode")
  fi
  python3 "$V/basalt_jobs.py" --quant "$MODEL_QUANT" --url "$MODEL_URL" \
    --header-cache "$R/header.bin" --meta-cache "$R/meta.json" \
    --backbone-dest "$MODEL_PATH" --backbone-jobs "$R/j_basalt_bb.json" \
    --engram-dest "$ENGRAM_PATH" --engram-jobs "$R/j_basalt_eng.json" \
    --engram-size-out "$R/engram_size.txt" "${TC_JOB_ARGS[@]}" > "$R/fetch.log" 2>&1 || { st "basalt_jobs FAILED ($(tail -3 "$R/fetch.log" 2>/dev/null | tr '\n' ' '))"; exit 1; }
  ENGRAM_HEAD_SIZE=$(cat "$R/engram_size.txt")
  if [ -n "${ENGRAM_PATH:-}" ] && [ "${ENGRAM_HEAD_SIZE:-0}" -gt 0 ]; then
    # Pre-create 0-block sparse Engram file so PleReader::open sees exact logical size during /load
    truncate -s "$ENGRAM_HEAD_SIZE" "$ENGRAM_PATH"
  fi
fi

# Launch parallel build + abliteration fetch + backbone fetch (+ SSD Engram tail if PARALLEL_TAIL=1)
SSD_WORKERS=$(( WORKERS < 16 ? WORKERS : 16 ))
PID_TAIL=""
if [ "${PARALLEL_TAIL:-0}" = 1 ]; then
  if [ -n "${ENGRAM_TAIL_PATH:-}" ] && [ -s "$R/j_basalt_eng_tail.json" ] && grep -q '"url"' "$R/j_basalt_eng_tail.json"; then
    { python3 "$V/pfetch.py" "$R/j_basalt_eng_tail.json" --workers "$SSD_WORKERS" --chunk-mb 64 --tag basalt-eng-tail --log "$R/fetch_tail.log" \
      && st "engram tail done ($ENGRAM_TAIL_PATH)" || st "engram tail FAILED"; } &
    PID_TAIL=$!
  elif [ "$STAGE_MODE" = "ram+ssd" ]; then
    { python3 "$V/pfetch.py" "$R/j_basalt_eng.json" --workers "$SSD_WORKERS" --chunk-mb 64 --tag basalt-eng --log "$R/fetch_tail.log" \
      && st "engram done ($ENGRAM_PATH)" || st "engram FAILED"; } &
    PID_TAIL=$!
  fi
fi

{ bash "$V/build.sh" > "$R/basalt_build.log" 2>&1 && st "basalt built" || st "basalt build FAILED ($(tail -1 "$R/build.txt" 2>/dev/null))"; } &
PID_BUILD=$!
PID_ABLIT=""
if [ "$UNCENSOR" = 1 ]; then
  fetch_abliteration_bg
  PID_ABLIT=$!
fi
BB_WORKERS=$WORKERS
BB_CHUNK=64
[[ "$MODEL_PATH" != /mnt/ram/* ]] && { BB_WORKERS=$SSD_WORKERS; BB_CHUNK=64; }
{ python3 "$V/pfetch.py" "$R/j_basalt_bb.json" --workers "$BB_WORKERS" --chunk-mb "$BB_CHUNK" --tag basalt-bb --log "$R/fetch.log" \
  && st "backbone fetched ($MODEL_QUANT -> $MODEL_PATH)" || st "backbone FAILED"; } &
PID_BB=$!

# Wait ONLY for build + abliteration + backbone (let SSD Engram tail keep streaming concurrently during /load)
wait "$PID_BUILD" "$PID_BB" ${PID_ABLIT:+"$PID_ABLIT"}
seen FAILED && { [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true; st "fetch/build FAILED, stopping"; exit 1; }

if [ "$UNCENSOR" = 1 ]; then
  python3 -I "$V/abliterate_basalt.py" "$MODEL_PATH" /content/patch/abliteration-edit.npz "$D/abliterate" \
    --scale "$UNCENSOR_SCALE" > "$R/patch.log" 2>&1 \
    && st "abliteration applied (scale=$UNCENSOR_SCALE)" || { [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true; st "abliteration FAILED ($(tail -1 "$R/patch.log" 2>/dev/null))"; exit 1; }
fi

if [ -n "${ENGRAM_TRANSCODE_MODE:-}" ]; then
  python3 "$V/basalt_jobs.py" --patch-engram-meta "$MODEL_PATH" \
    --engram-dst-type "$ENGRAM_DST_TYPE" \
    --engram-dst-type-id "$ENGRAM_DST_TYPE_ID" \
    --engram-dst-row-bytes "$ENGRAM_DST_ROW_BYTES" > "$R/engram_meta.log" 2>&1 \
    && st "engram meta patched (${ENGRAM_DST_TYPE}, 100% RAM)" || { st "engram meta patch FAILED ($(tail -1 "$R/engram_meta.log" 2>/dev/null))"; exit 1; }
fi

bash "$V/serve.sh"
st "server started"
wait_server_health || exit 1

# Start RAM guard early so overlapping ram+ram Engram streaming is always protected
if [[ "$ENGRAM_PATH" == /mnt/ram/* ]]; then
  ( for _ in $(seq 1 600); do [ -f "$R/READY" ] && exit 0; a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
      [ "$a" -lt 1200 ] && { for p in $(pgrep -f "[p]fetch(\.py|_c)"); do kill "$p" 2>/dev/null || true; done; st "GUARD: ${a} MiB RAM available, engram fetch stopped FAILED"; exit 0; }; sleep 2; done ) &
  PID_RAM_GUARD=$!
fi

# Eager weight load (POST /v1/load with model awaits v0.7.0 async registration #1243;
# punch-on-read reclaims Wave 1 cuda0 storage in ~2.5s so ram+ram Engram streaming overlaps Wave 2!)
LOAD_BODY=$(python3 -c 'import json, os; print(json.dumps({"model": os.environ["MODEL_ALIAS"]}))')
PID_ENG_EARLY=""
if [ "$STAGE_MODE" = "ram+ram" ] && [ -n "${BASALT_PUNCH_FILE:-}" ] && [ "${BASALT_ENGRAM_LAZY_OPEN:-0}" != 1 ] \
  && [[ "$ENGRAM_PATH" == /mnt/ram/* ]] && [ -s "$R/j_basalt_eng.json" ] && grep -q '"url"' "$R/j_basalt_eng.json"; then
  curl -sf --max-time 900 -X POST -H "$(hdr)" -H "Content-Type: application/json" -d "$LOAD_BODY" \
    "http://127.0.0.1:$PORT/v1/load" > "$R/load.json" 2>&1 &
  PID_LOAD=$!
  while kill -0 "$PID_LOAD" 2>/dev/null; do
    MOD_BLKS=$(stat -c '%b' "$MODEL_PATH" 2>/dev/null || echo 999999999)
    # 134217728 512-byte sectors == 64 GiB: reached right after Wave 1 (cuda0 ~84 GiB) is punched
    if [ "${MOD_BLKS:-999999999}" -lt 134217728 ]; then
      { python3 "$V/pfetch.py" "$R/j_basalt_eng.json" --workers "$WORKERS" --chunk-mb 64 --tag basalt-eng --log "$R/fetch.log" \
        && st "engram done ($ENGRAM_PATH)" || st "engram FAILED"; } &
      PID_ENG_EARLY=$!
      break
    fi
    sleep 0.2
  done
  if wait "$PID_LOAD"; then
    st "weights loaded"
  else
    [ -n "$PID_ENG_EARLY" ] && kill "$PID_ENG_EARLY" 2>/dev/null || true
    [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true
    st "weights load FAILED ($(tail -5 "$R/server.log" 2>/dev/null | tr '\n' ' '))"; exit 1
  fi
else
  curl -sf --max-time 900 -X POST -H "$(hdr)" -H "Content-Type: application/json" -d "$LOAD_BODY" \
    "http://127.0.0.1:$PORT/v1/load" > "$R/load.json" 2>&1 && st "weights loaded" || {
      [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true
      st "weights load FAILED ($(tail -5 "$R/server.log" 2>/dev/null | tr '\n' ' '))"; exit 1;
    }
fi

VRAM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if [ "${VRAM:-0}" -lt 60000 ]; then
  [ -n "$PID_ENG_EARLY" ] && kill "$PID_ENG_EARLY" 2>/dev/null || true
  [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true
  st "GUARD: VRAM ${VRAM} MiB after /load FAILED"; exit 1
fi
if [ -n "${BASALT_PUNCH_FILE:-}" ]; then
  python3 "$V/basalt_jobs.py" --backbone-dest "$MODEL_PATH" --punch-sections dspark/gguf dense > "$R/punch.txt" 2>&1 || true
fi
st "pin: VRAM ${VRAM} MiB, model $(du -sh "$MODEL_PATH" | awk '{print $1}'), mode=$STAGE_MODE"

if [ "${BASALT_ENGRAM_LAZY_OPEN:-0}" = 1 ]; then
  MEM_AVAIL_GIB=$(awk '/MemAvailable/ {printf "%.2f", $2/1048576}' /proc/meminfo)
  FIN_MSG=$(python3 "$V/basalt_jobs.py" --finalize-engram \
    --plan-json "$R/engram_plan.json" \
    --mem-avail-gib "$MEM_AVAIL_GIB" \
    --ram-dir /mnt/ram \
    --ssd-file "$ENGRAM_TAIL_PATH" \
    --layout-out "$BASALT_ENGRAM_LAYOUT" \
    --ram-jobs-out "$R/j_basalt_eng.json" \
    --ssd-extra-jobs-out "$R/j_basalt_eng_tail_extra.json" 2>&1) || {
      [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true
      st "engram finalize FAILED ($FIN_MSG)"; exit 1;
    }
  st "$FIN_MSG"

  # If 100% of Engram fit in RAM windows, cancel any unnecessary background SSD tail fetch
  if ! grep -q '^ssd ' "$BASALT_ENGRAM_LAYOUT"; then
    [ -n "$PID_TAIL" ] && { kill "$PID_TAIL" 2>/dev/null || true; PID_TAIL=""; }
    rm -f "$ENGRAM_TAIL_PATH"
  elif [ "${PARALLEL_TAIL:-0}" = 0 ] && [ -s "$R/j_basalt_eng_tail_extra.json" ] && grep -q '"url"' "$R/j_basalt_eng_tail_extra.json"; then
    mv -f "$R/j_basalt_eng_tail_extra.json" "$R/j_basalt_eng_tail.json"
    { python3 "$V/pfetch.py" "$R/j_basalt_eng_tail.json" --workers "$SSD_WORKERS" --chunk-mb 64 --tag basalt-eng-tail --log "$R/fetch_tail.log" \
      && st "engram tail done ($ENGRAM_TAIL_PATH)" || st "engram tail FAILED"; } &
    PID_TAIL=$!
  fi

  if [ -s "$R/j_basalt_eng.json" ] && grep -q '"url"' "$R/j_basalt_eng.json"; then
    python3 "$V/pfetch.py" "$R/j_basalt_eng.json" --workers "$WORKERS" --chunk-mb 64 --tag basalt-eng --log "$R/fetch.log" \
      && st "engram RAM windows done" || { [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true; st "engram FAILED"; exit 1; }
  fi
  if [ -n "$PID_TAIL" ]; then
    wait "$PID_TAIL"
  fi
  if [ -s "$R/j_basalt_eng_tail_extra.json" ] && grep -q '"url"' "$R/j_basalt_eng_tail_extra.json"; then
    python3 "$V/pfetch.py" "$R/j_basalt_eng_tail_extra.json" --workers "$SSD_WORKERS" --chunk-mb 64 --tag basalt-eng-tail-extra --log "$R/fetch_tail.log" \
      && st "engram tail delta done ($ENGRAM_TAIL_PATH)" || { st "engram tail delta FAILED"; exit 1; }
  fi
else
  # Non-hybrid fast path (ram+ram stq-1.75 / ud-iq1_m, ram+ssd, ssd+ssd)
  if [ -n "$PID_ENG_EARLY" ]; then
    wait "$PID_ENG_EARLY" || { [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true; st "engram FAILED"; exit 1; }
  elif [ -n "${ENGRAM_PATH:-}" ] && [ -s "$R/j_basalt_eng.json" ] && grep -q '"url"' "$R/j_basalt_eng.json"; then
    if [ "$STAGE_MODE" != "ram+ssd" ] || [ "${PARALLEL_TAIL:-0}" = 0 ]; then
      ENG_WORKERS=$WORKERS
      ENG_CHUNK=64
      [[ "$ENGRAM_PATH" != /mnt/ram/* ]] && { ENG_WORKERS=$SSD_WORKERS; ENG_CHUNK=64; }
      python3 "$V/pfetch.py" "$R/j_basalt_eng.json" --workers "$ENG_WORKERS" --chunk-mb "$ENG_CHUNK" --tag basalt-eng --log "$R/fetch.log" \
        && st "engram done ($ENGRAM_PATH)" || { [ -n "$PID_TAIL" ] && kill "$PID_TAIL" 2>/dev/null || true; st "engram FAILED"; exit 1; }
    fi
  fi
  if [ -n "$PID_TAIL" ]; then
    wait "$PID_TAIL"
  fi
fi

seen FAILED && { st "engram FAILED"; exit 1; }
free -b > "$R/free_after_engram.txt"
touch "$R/READY"
run_warmup_and_gate
