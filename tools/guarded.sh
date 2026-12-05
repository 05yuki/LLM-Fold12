#!/usr/bin/env bash
# guarded.sh: run a command inside a user systemd scope with MemoryMax, no swap,
# oom_score_adj=1000, and a MemAvailable watchdog so a shared desktop is never OOM-killed.
#
# Usage:
#   guarded.sh start UNIT LOG MAX_GIB MIN_FREE_GIB -- command...
#   guarded.sh stop UNIT
#   guarded.sh status UNIT
# Passing "auto" for MAX_GIB or MIN_FREE_GIB derives safe limits from /proc/meminfo.
set -euo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

_mem_gib() {
  awk -v k="$1" '$1 == k":" {print int($2 / 1048576)}' /proc/meminfo
}

case "${1:-}" in
start)
  UNIT="$2" LOG="$3" MAX="$4" MINFREE="$5"; shift 5
  [[ "${1:-}" == "--" ]] && shift
  TOT="$(_mem_gib MemTotal)"
  AVAIL="$(_mem_gib MemAvailable)"
  if [[ "$MINFREE" == "auto" ]]; then
    MINFREE=$(( TOT / 10 ))
    [[ "$MINFREE" -lt 8 ]] && MINFREE=8
  fi
  if [[ "$MAX" == "auto" ]]; then
    MAX=$(( AVAIL - MINFREE ))
    [[ "$MAX" -lt 8 ]] && MAX=8
  fi
  if systemctl --user is-active -q "$UNIT.scope" 2>/dev/null; then
    echo "$UNIT is running already" >&2
    exit 2
  fi
  setsid nohup env _LLM_FOLD12_GUARDED=1 \
    systemd-run --user --scope --quiet --unit="$UNIT" \
    -p "MemoryMax=${MAX}G" -p MemorySwapMax=0 \
    choom -n 1000 -- "$@" > "$LOG" 2>&1 < /dev/null &
  setsid nohup "$0" watch "$UNIT" "$MINFREE" "$LOG" > /dev/null 2>&1 < /dev/null &
  echo "started $UNIT (MemoryMax ${MAX}G, killed under ${MINFREE} GiB MemAvailable), log $LOG"
  ;;
watch)
  UNIT="$2" MINFREE="$3" LOG="$4"
  for _ in $(seq 50); do
    systemctl --user is-active -q "$UNIT.scope" 2>/dev/null && break
    sleep 0.1
  done
  while systemctl --user is-active -q "$UNIT.scope" 2>/dev/null; do
    avail="$(_mem_gib MemAvailable)"
    if [[ "$avail" -lt "$MINFREE" ]]; then
      echo "GUARD $(date +%T): ${avail} GiB available < ${MINFREE} GiB: killing ${UNIT}" >> "$LOG"
      systemctl --user kill -s KILL "$UNIT.scope" 2>/dev/null || true
      exit 0
    fi
    sleep 0.2
  done
  ;;
stop)
  UNIT="$2"
  systemctl --user stop "$UNIT.scope" 2>/dev/null || true
  systemctl --user is-active "$UNIT.scope" 2>/dev/null || true
  ;;
status)
  UNIT="$2"
  systemctl --user status --no-pager "$UNIT.scope" 2>/dev/null || true
  ;;
*)
  sed -n "2,10p" "$0"
  exit 1
  ;;
esac
