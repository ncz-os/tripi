#!/usr/bin/env bash
# Toggle Orange Pi 6 Plus (CIX P1 / Sky1) peak inference performance mode safely.
# Usage:
#   ./scripts/perf_mode.sh on      # Enable CPU boost (2.2-2.6 GHz), performance gov, Mali-G720 1 GHz lock
#   ./scripts/perf_mode.sh off     # Restore default power-saving schedutil + 72 MHz GPU min_freq
#   ./scripts/perf_mode.sh status  # Show current clocks/governors
#
# NOTE: Never writes to Zhouyi NPU devfreq sysfs (firmware boots NPU at full 1.2 GHz).
set -euo pipefail

CMD="${1:-status}"
POLICIES=(policy0 policy5 policy7 policy9)
SUDO=()
[[ ${EUID:-$(id -u)} -ne 0 ]] && SUDO=(sudo)

show_status() {
    echo "CPU boost: $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo N/A)"
    for p in "${POLICIES[@]}"; do
        d="/sys/devices/system/cpu/cpufreq/$p"
        [[ -d "$d" ]] || continue
        printf "  %-7s (cpus %-4s): gov=%-11s cur=%4d MHz  max=%4d MHz\n" \
            "$p" "$(cat "$d/affected_cpus")" "$(cat "$d/scaling_governor")" \
            "$(( $(cat "$d/scaling_cur_freq") / 1000 ))" "$(( $(cat "$d/scaling_max_freq") / 1000 ))"
    done
    if [[ -r /sys/class/devfreq/15000000.gpu/cur_freq ]]; then
        printf "  GPU 15000000.gpu : gov=%-15s cur=%4d MHz  min=%4d MHz\n" \
            "$(cat /sys/class/devfreq/15000000.gpu/governor)" \
            "$(( $(cat /sys/class/devfreq/15000000.gpu/cur_freq) / 1000000 ))" \
            "$(( $(cat /sys/class/devfreq/15000000.gpu/min_freq) / 1000000 ))"
    fi
}

case "$CMD" in
    on)
        echo 1 | "${SUDO[@]}" tee /sys/devices/system/cpu/cpufreq/boost >/dev/null
        for p in "${POLICIES[@]}"; do
            [[ -d "/sys/devices/system/cpu/cpufreq/$p" ]] || continue
            echo performance | "${SUDO[@]}" tee "/sys/devices/system/cpu/cpufreq/$p/scaling_governor" >/dev/null
        done
        if [[ -e /sys/class/devfreq/15000000.gpu/min_freq ]]; then
            echo 1000000000 | "${SUDO[@]}" tee /sys/class/devfreq/15000000.gpu/min_freq >/dev/null
        fi
        if [[ -e /dev/cpu_dma_latency ]]; then
            "${SUDO[@]}" chmod 666 /dev/cpu_dma_latency
        fi
        echo "[ok] TriPi CIX P1 peak performance mode ENABLED:"
        show_status
        ;;
    off)
        for p in "${POLICIES[@]}"; do
            [[ -d "/sys/devices/system/cpu/cpufreq/$p" ]] || continue
            echo schedutil | "${SUDO[@]}" tee "/sys/devices/system/cpu/cpufreq/$p/scaling_governor" >/dev/null
        done
        echo 0 | "${SUDO[@]}" tee /sys/devices/system/cpu/cpufreq/boost >/dev/null
        if [[ -e /sys/class/devfreq/15000000.gpu/min_freq ]]; then
            echo 72000000 | "${SUDO[@]}" tee /sys/class/devfreq/15000000.gpu/min_freq >/dev/null
        fi
        if [[ -e /dev/cpu_dma_latency ]]; then
            "${SUDO[@]}" chmod 600 /dev/cpu_dma_latency
        fi
        echo "[ok] TriPi CIX P1 default power-saving mode RESTORED:"
        show_status
        ;;
    status)
        show_status
        ;;
    *)
        echo "Usage: $0 {on|off|status}" >&2
        exit 1
        ;;
esac
