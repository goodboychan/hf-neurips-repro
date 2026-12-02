#!/usr/bin/env bash
# Watch a systemd user unit: every INTERVAL seconds append a memory sample to a CSV and stop the
# unit if the machine's MemAvailable drops below MIN_AVAIL_GB (repo rule: stop below 20 GiB).
# Columns: unix_time, mem_available_gib, unit_host_mem_gib (cgroup), unit_cuda_mib (nvidia-smi)
# Usage: scripts/mem_watchdog.sh <unit> <csv> [min_avail_gb=20] [interval=5]
set -uo pipefail
UNIT="$1"; CSV="$2"; MIN_AVAIL_GB="${3:-20}"; INTERVAL="${4:-5}"
echo "time,mem_available_gib,unit_host_mem_gib,unit_cuda_mib" > "$CSV"
# wait for the unit to come up
for _ in $(seq 30); do systemctl --user is-active --quiet "$UNIT" && break; sleep 1; done
while systemctl --user is-active --quiet "$UNIT"; do
  avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  cg="/sys/fs/cgroup$(systemctl --user show -p ControlGroup --value "$UNIT")"
  host_b=$(cat "$cg/memory.current" 2>/dev/null || echo 0)
  pids=$(cat "$cg/cgroup.procs" 2>/dev/null | tr '\n' ' ')
  cuda_mib=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', *' -v p=" $pids" '{ if (index(p, " " $1 " ")) s += $2 } END { print s + 0 }')
  awk -v t="$(date +%s)" -v a="$avail_kb" -v h="$host_b" -v c="$cuda_mib" \
    'BEGIN { printf "%d,%.1f,%.2f,%d\n", t, a/1048576, h/1073741824, c }' >> "$CSV"
  if [ "$avail_kb" -lt $((MIN_AVAIL_GB * 1048576)) ]; then
    echo "$(date +%s),WATCHDOG: MemAvailable below ${MIN_AVAIL_GB} GiB, stopping $UNIT" >> "$CSV"
    systemctl --user stop "$UNIT"
    break
  fi
  sleep "$INTERVAL"
done
