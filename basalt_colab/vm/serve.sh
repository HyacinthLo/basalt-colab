#!/bin/bash
# Starts basalt serve detached on $PORT (18081) with native Basalt v0.12.0 v2 schema:
#   - native shared KV pool (max-running defaults to 1 in v0.7.2+; set 2..64 for concurrent slots; CTX up to 1,048,576)
#   - elastic FP8/FP16/INT8 KV, default Host RAM KV on Mistral 5 Flash, Dynamic Vision, 32 GiB Disk Conversation Cache
set -uo pipefail
S=/content/src/basalt
R=/content/res
BIN="$S/bin/basalt"
[ -x "$BIN" ] || BIN="$S/build/bin/basalt"
export MODEL_FAMILY=${MODEL_FAMILY:-deepseek41}
export PORT=${PORT:-18081}
export CTX=${CTX:-262144}
export MAX_RUNNING=${MAX_RUNNING:-0}
export KV_TYPE=${KV_TYPE:-fp8}
export KV_RESIDENT=${KV_RESIDENT:-auto}
export VISION_MODE=${VISION_MODE:-dynamic}
export SPEC_MAX=${SPEC_MAX:-6}
export DRAFT_EXPERTS=${DRAFT_EXPERTS:-32}
export VRAM_RESERVE=${VRAM_RESERVE:-450}
export RAM_BUDGET=${RAM_BUDGET:-55}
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

python3 - "$R/basalt_config.json" <<'EOF'
import json, os, sys
fam = os.environ.get("MODEL_FAMILY", "deepseek41").strip().lower()
is_m5 = fam == "mistral5-flash"
ar = os.environ["ANSWER_ROOM"]
spec = int(os.environ["SPEC_MAX"])
max_running = int(os.environ.get("MAX_RUNNING", "0"))
kvr = os.environ.get("KV_RESIDENT", "auto").strip().lower()
model = {
    "model": os.environ["MODEL_PATH"],
    "alias": os.environ["MODEL_ALIAS"],
    "gpu": "0",
    "max-context": int(os.environ["CTX"]),
    "kv": os.environ["KV_TYPE"],
    "vision": os.environ["VISION_MODE"],
    "spec": spec,
    "answer-room": int(ar) if ar.isdigit() else ar,
    "idle-unload": 0,
}
if is_m5:
    if kvr in ("", "auto", "host", "ram"):
        model["kv-resident"] = "host"
else:
    model["draft-experts"] = int(os.environ["DRAFT_EXPERTS"]) if spec > 0 else 0
if max_running > 0:
    model["max-running"] = max_running
sampling_raw = os.environ.get("BASALT_SAMPLING_JSON", "").strip()
if sampling_raw:
    for k, v in json.loads(sampling_raw).items():
        model[k] = v

engine = {
    "vram-reserve-mib": int(os.environ["VRAM_RESERVE"]),
}
if int(os.environ["RAM_BUDGET"]) > 0:
    engine["resident-budget-gib"] = int(os.environ["RAM_BUDGET"])
if int(os.environ["POOL_WORKERS"]) > 0:
    engine["pool-workers"] = int(os.environ["POOL_WORKERS"])
rt = os.environ.get("ROUTING_MODE", "exact").strip().lower()
if not is_m5 and rt == "balanced":
    engine["route-prior"] = 0.1
    engine["route-tail-skip"] = 5
if int(os.environ["CONV_CACHE_MIB"]) > 0:
    engine["conversation-cache-disk-mib"] = int(os.environ["CONV_CACHE_MIB"])
    engine["conversation-cache-dir"] = os.environ["CONV_CACHE_DIR"]

cfg = {
    "version": 2,
    "models": [model],
    "engine": engine,
    "server": {
        "host": "127.0.0.1",
        "port": int(os.environ["PORT"]),
        "allowed-host": ["*"],
    },
}
open(sys.argv[1], "w").write(json.dumps(cfg, indent=2) + "\n")
EOF

if [ -d /mnt/ram/pydeps ]; then
  export PYTHONPATH="/mnt/ram/pydeps${PYTHONPATH:+:$PYTHONPATH}"
fi
if [ "$MODEL_FAMILY" != "mistral5-flash" ]; then
  export BASALT_ENGRAM_FILE="$ENGRAM_PATH"
  if [ "${BASALT_ENGRAM_LAZY_OPEN:-0}" = 1 ] && [ -n "${BASALT_ENGRAM_LAYOUT:-}" ]; then
    export BASALT_ENGRAM_LAZY_OPEN=1
    export BASALT_ENGRAM_LAYOUT
    export BASALT_ENGRAM_CACHE_MIB="$ENGRAM_CACHE_MIB"
    export BASALT_ENGRAM_INFLIGHT="$ENGRAM_INFLIGHT"
  else
    if [[ "$ENGRAM_PATH" == /mnt/ram/* ]]; then
      export BASALT_ENGRAM_MMAP=1
    fi
    if [ -n "${ENGRAM_TAIL_PATH:-}" ]; then
      export BASALT_ENGRAM_TAIL_FILE="$ENGRAM_TAIL_PATH"
      export BASALT_ENGRAM_CACHE_MIB="$ENGRAM_CACHE_MIB"
      export BASALT_ENGRAM_INFLIGHT="$ENGRAM_INFLIGHT"
    elif [[ "$ENGRAM_PATH" == /mnt/ram/* ]]; then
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
  if [ -n "${BASALT_WAVE_FETCH_CMD:-}" ]; then
    export BASALT_WAVE_FETCH_CMD BASALT_EXPERTS_RANGE BASALT_WAVE_CHUNK_GIB
    export MODEL_URL MODEL_PATH MODEL_FILE_BYTES WORKERS
    [ -n "${BOOT_T0:-}" ] && export BOOT_T0
    [ -n "${HF_HDR:-}" ] && export HF_HDR
  fi
fi
echo "$BIN serve --config $R/basalt_config.json --api-key-file /content/secrets/key" > $R/serve_cmd.txt
cd "$S" || exit 1
setsid nohup env ${FLASH_LD_PRELOAD:+LD_PRELOAD="$FLASH_LD_PRELOAD"} ${FLASH_VFILE_CONFIG:+BASALT_VFILE_CONFIG="$FLASH_VFILE_CONFIG"} \
  "$BIN" serve --config "$R/basalt_config.json" --api-key-file /content/secrets/key \
  > "$R/server.log" 2>&1 < /dev/null &
echo $! > "$R/server.pid"
