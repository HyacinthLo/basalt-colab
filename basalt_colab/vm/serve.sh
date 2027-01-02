#!/bin/bash
# Starts basalt serve detached on $PORT (18081) with native Basalt v0.12.0 v2 schema:
#   - native shared KV pool (max-running defaults to 4; set 1 for solo peak or 2..64 for concurrency; CTX defaults to 1,048,576)
#   - elastic FP8/FP16/INT8 KV, default Host RAM KV on Mistral 5 Flash, Dynamic Vision, 32 GiB Disk Conversation Cache
set -uo pipefail
S=/content/src/basalt
R=/content/res
V=/content/vm
BIN="$S/bin/basalt"
[ -x "$BIN" ] || BIN="$S/build/bin/basalt"
export MODEL_FAMILY=${MODEL_FAMILY:-deepseek41}
export PORT=${PORT:-18081}
export CTX=${CTX:-1048576}
export MAX_RUNNING=${MAX_RUNNING:-4}
export KV_TYPE=${KV_TYPE:-fp8}
export KV_RESIDENT=${KV_RESIDENT:-auto}
export VISION_MODE=${VISION_MODE:-dynamic}
export SPEC_MAX=${SPEC_MAX:-6}
export DRAFT_EXPERTS=${DRAFT_EXPERTS:-32}
export VRAM_RESERVE=${VRAM_RESERVE:-450}
export RAM_BUDGET=${RAM_BUDGET:-0}
export ROUTING_MODE=${ROUTING_MODE:-exact}
export POOL_WORKERS=${POOL_WORKERS:-0}
export ENGRAM_CACHE_MIB=${ENGRAM_CACHE_MIB:-4096}
export ENGRAM_INFLIGHT=${ENGRAM_INFLIGHT:-256}
export ANSWER_ROOM=${ANSWER_ROOM:-auto}
export MODEL_PATH=${MODEL_PATH:-/mnt/ram/model.basalt}
export ENGRAM_PATH=${ENGRAM_PATH:-/mnt/ram/engram.bin}
export MODEL_ALIAS=${MODEL_ALIAS:-DeepSeek-V4.1-Flash-1214-STQ-1.75}
export CONV_CACHE_MIB=${CONV_CACHE_MIB:-32768}
export CONV_CACHE_DIR=${CONV_CACHE_DIR:-/content/conv_cache}
export BASALT_SAMPLING_JSON=${BASALT_SAMPLING_JSON:-}
mkdir -p "$CONV_CACHE_DIR"

python3 "$V/_basalt_pack.py" render-serve-config "$R/basalt_config.json"

if [ -d /mnt/ram/pydeps ]; then
  export PYTHONPATH="/mnt/ram/pydeps${PYTHONPATH:+:$PYTHONPATH}"
fi
if [ "$MODEL_FAMILY" != "mistral5" ]; then
  export BASALT_ENGRAM_FILE="$ENGRAM_PATH"
  if [ "${BASALT_ENGRAM_LAZY_OPEN:-0}" = 1 ] && [ -n "${BASALT_ENGRAM_LAYOUT:-}" ]; then
    export BASALT_ENGRAM_LAZY_OPEN=1
    export BASALT_ENGRAM_LAYOUT
    export BASALT_ENGRAM_CACHE_MIB="$ENGRAM_CACHE_MIB"
    export BASALT_ENGRAM_INFLIGHT="$ENGRAM_INFLIGHT"
  else
    if [[ "$ENGRAM_PATH" == /mnt/ram/* ]]; then
      export BASALT_ENGRAM_MMAP=1
      # Pure RAM Engram uses zero-copy mmap() directly; disable redundant RowCache
      export BASALT_ENGRAM_CACHE_MIB=0
    else
      export BASALT_ENGRAM_CACHE_MIB="$ENGRAM_CACHE_MIB"
      export BASALT_ENGRAM_INFLIGHT="$ENGRAM_INFLIGHT"
    fi
  fi
  if [ -n "${BASALT_PUNCH_FILE:-}" ]; then
    export BASALT_PUNCH_FILE
  fi
fi

ENV_ARGS=()
if [ -n "${FLASH_LD_PRELOAD:-}" ]; then
  ENV_ARGS+=("LD_PRELOAD=$FLASH_LD_PRELOAD")
  ENV_ARGS+=("BASALT_VFILE_PREFETCH=1")
  ENV_ARGS+=("BASALT_LOADER_STREAM_ORDER=1")
fi
[ -n "${FLASH_VFILE_CONFIG:-}" ] && ENV_ARGS+=("BASALT_VFILE_CONFIG=$FLASH_VFILE_CONFIG")
{
  printf '%q ' "${ENV_ARGS[@]}" "$BIN" serve --config "$R/basalt_config.json" --api-key-file /content/secrets/key
  printf '\n'
} > "$R/serve_cmd.txt"

cd "$S" || exit 1
setsid nohup env "${ENV_ARGS[@]}" \
  "$BIN" serve --config "$R/basalt_config.json" --api-key-file /content/secrets/key \
  > "$R/server.log" 2>&1 < /dev/null &
echo $! > "$R/server.pid"
