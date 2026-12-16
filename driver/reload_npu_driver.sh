#!/usr/bin/env bash
# Safely swap stock armchina_npu module for zero-copy sky1-zhouyi-v3-driver aipu.ko
# Non-persistent across reboots (does not modify /lib/modules), safe for DT-booted 6.19+ kernels.
set -euo pipefail

KO_PATH="${1:-${TRIPI_NPU_KO:-$HOME/projects/llm-bringup/sky1-zhouyi-v3-driver/driver/aipu.ko}}"

if [[ ! -f "$KO_PATH" ]]; then
    echo "ERROR: aipu.ko not found at $KO_PATH" >&2
    exit 1
fi

if lsmod | grep -q '^aipu '; then
    echo "[ok] zero-copy aipu.ko is already loaded."
    ls -la /dev/aipu
    exit 0
fi

if lsmod | grep -q '^armchina_npu '; then
    echo "[1/3] Unloading stock armchina_npu..."
    sudo rmmod armchina_npu
fi

echo "[2/3] Loading zero-copy $KO_PATH..."
sudo insmod "$KO_PATH"
sleep 0.3

echo "[3/3] Setting /dev/aipu permissions and verifying..."
sudo chmod 666 /dev/aipu
ls -la /dev/aipu
dmesg | tail -n 12 | grep -i aipu || true
echo "[ok] Zhouyi V3 zero-copy NPU driver active (NOTE: never write to NPU devfreq sysfs!)."
