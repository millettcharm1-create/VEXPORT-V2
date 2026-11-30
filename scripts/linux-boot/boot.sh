#!/bin/bash
# Boot the packaged port under Wine with the network off (unshare -rn: user + network namespace, no root).
# usage: boot.sh dry-run|init|run [seconds]     (run defaults to 150 s, then the title is stopped)
# Traces stay local in /opt/vexport/traces: they can quote game data, never post them.
set -u
usage() {
  echo "usage: boot.sh dry-run|init|run [seconds]"
}

if [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi
if [ $# -lt 1 ] || [ $# -gt 2 ]; then
  usage >&2
  exit 2
fi

MODE=$1
SECS=${2:-150}
case "$MODE" in
  dry-run|init|run) ;;
  *)
    echo "boot.sh: invalid mode: $MODE (expected dry-run, init, or run)" >&2
    exit 2
    ;;
esac
if ! [[ "$SECS" =~ ^[1-9][0-9]*$ ]]; then
  echo "boot.sh: invalid seconds: $SECS (expected positive integer)" >&2
  exit 2
fi

OUT=${VEXPORT_OUT:-/opt/vexport}
REPO=${VEXPORT_REPO:-$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)}   # the checkout this script is in
WINE=${WINE:-wine}   # e.g. WINE=".../Proton - Experimental/files/bin/wine" WINEPREFIX=~/.local/share/vexport-proton/pfx
PYTHON3=${PYTHON3:-python3}
UNSHARE=${UNSHARE:-unshare}
TIMEOUT=${TIMEOUT:-timeout}
GAME_DIR=${VEXPORT_GAME_DIR:-/opt/gta6/GTA6.Xbox.v1.0.2.1}
GAME_WIN=${VEXPORT_GAME_WIN:-'Z:\opt\gta6\GTA6.Xbox.v1.0.2.1'}
EXE=${VEXPORT_EXE:-$GAME_DIR/game_scarlett_master.exe}
OVERLAY_WIN=${VEXPORT_OVERLAY_WIN:-'Z:\opt\vexport\overlay'}
GTA6RT=${GTA6RT:-$OUT/gta6rt.exe}; [ -f "$GTA6RT" ] || GTA6RT=$REPO/runtime/build/boot/gta6rt.exe   # GTA6RT=<your build>/gta6rt.exe boots a private build without installing it

if [ ! -f "$GTA6RT" ]; then
  echo "boot.sh: missing gta6rt executable: $GTA6RT" >&2
  exit 2
fi
if ! command -v "$UNSHARE" >/dev/null 2>&1; then
  echo "boot.sh: missing required command: $UNSHARE" >&2
  exit 2
fi
if [ "$MODE" = run ] && ! command -v "$TIMEOUT" >/dev/null 2>&1; then
  echo "boot.sh: missing required command: $TIMEOUT" >&2
  exit 2
fi
if ! command -v "$WINE" >/dev/null 2>&1; then
  echo "boot.sh: missing required Wine binary: $WINE" >&2
  exit 2
fi

STAMP=$(date +%H%M%S)
T=$OUT/traces; mkdir -p "$T" "$OUT/overlay" "$OUT/cache/nv"

export WINEPREFIX=${WINEPREFIX:-$HOME/.local/share/vexport-wine} WINEDEBUG=${WINEDEBUG:--all} WINEDLLOVERRIDES="mscoree,mshtml="
export VEXPORT_D3D12=vulkan
export VEXPORT_SHADERS=$OUT/work/shaders/spirv
export VEXPORT_ARENA_MB=${VEXPORT_ARENA_MB:-2048}
export VEXPORT_PIPELINE_CACHE_BYTES=${VEXPORT_PIPELINE_CACHE_BYTES:-4294967296}
export VEXPORT_STARTUP_CACHE_CHECKPOINTS=1
export __GL_SHADER_DISK_CACHE=1 __GL_SHADER_DISK_CACHE_PATH=$OUT/cache/nv __GL_SHADER_DISK_CACHE_SIZE=21474836480
export __GL_SHADER_DISK_CACHE_SKIP_CLEANUP=1
[ -n "${SKIP_INT3:-}" ] && export VEXPORT_SKIP_INT3=1

TRACE_WIN=${VEXPORT_TRACE_WIN:-"Z:\\opt\\vexport\\traces\\boot-$MODE-$STAMP.jsonl"}
D3D=$T/d3d12-$MODE-$STAMP.log

args=(--"$MODE" "$EXE" --game-dir "$GAME_WIN" --overlay "$OVERLAY_WIN" --trace "$TRACE_WIN")
[ "$MODE" = run ] && args+=(--trace-d3d12)
echo "[boot] $MODE  gta6rt=$GTA6RT  trace=$T/boot-$MODE-$STAMP.jsonl  d3d12=$D3D"
# unshare: new user + network namespace, so the title has no network at all
if [ "$MODE" = run ]; then
  "$TIMEOUT" --signal=INT --kill-after=20 "$SECS" "$UNSHARE" -rn "$WINE" "$GTA6RT" "${args[@]}" > "$T/stdout-$MODE-$STAMP.log" 2> "$D3D"
else
  "$UNSHARE" -rn "$WINE" "$GTA6RT" "${args[@]}" > "$T/stdout-$MODE-$STAMP.log" 2> "$D3D"
fi
rc=$?; echo "[boot] exit=$rc"
sleep 0
if [ -f "$REPO/tools/boot_trace.py" ]; then
  "$PYTHON3" -I "$REPO/tools/boot_trace.py" "$T/boot-$MODE-$STAMP.jsonl" --d3d12 "$D3D" > "$T/summary-$MODE-$STAMP.txt" 2>&1 || true
  echo "[boot] summary: $T/summary-$MODE-$STAMP.txt"
fi
exit "$rc"
