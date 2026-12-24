#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Safe OS + RTX 4060 Laptop GPU Tuning Utility for NTransformer Training.
# Supports: status | apply | reset (saves original settings for clean reset).

set -euo pipefail

SUBCMD="${1:-status}"
GPU_ID="${GPU_ID:-0}"
TARGET_PL="${TARGET_PL:-105}"
MIN_GR_CLOCK="${MIN_GR_CLOCK:-2100}"
PCORE_LIST="${PCORE_LIST:-0-11}"
STATE_FILE="${NEURATAL_GPU_TUNE_STATE:-/var/run/neuratal_rtx4060_orig.env}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[gpu_tune] ERROR: nvidia-smi not found in PATH" >&2
  exit 1
fi

query_gpu() {
  nvidia-smi -i "$GPU_ID" --query-gpu=name,persistence_mode,power.draw,power.limit,power.default_limit,power.min_limit,power.max_limit,temperature.gpu,clocks.gr,clocks.max.gr,clocks.mem,clocks.max.mem,pstate,clocks_throttle_reasons.active \
    --format=csv,noheader 2>/dev/null || true
}

supports_power_limit() {
  local pl
  pl="$(nvidia-smi -i "$GPU_ID" --query-gpu=power.limit --format=csv,noheader,nounits 2>/dev/null || true)"
  [[ "$pl" != "[N/A]" && -n "$pl" ]]
}

check_powerd() {
  if command -v systemctl >/dev/null 2>&1; then
    systemctl is-active nvidia-powerd 2>/dev/null || echo "inactive/not-installed"
  else
    echo "unknown"
  fi
}

get_thp_mode() {
  if [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]]; then
    sed -n 's/.*\[\([^]]*\)\].*/\1/p' /sys/kernel/mm/transparent_hugepage/enabled
  else
    echo "N/A"
  fi
}

get_nvidia_irqs() {
  if [[ -r /proc/interrupts ]]; then
    awk '/nvidia/{gsub(":", "", $1); print $1}' /proc/interrupts || true
  fi
}

print_status() {
  echo "=== RTX 4060 Laptop GPU & Host OS Status (GPU ${GPU_ID}) ==="
  local raw
  raw="$(query_gpu)"
  if [[ -z "$raw" ]]; then
    echo "Unable to query GPU ${GPU_ID} via nvidia-smi."
    return 1
  fi
  IFS=',' read -r name pm pdraw plim pdef pmin pmax temp cgr cmaxgr cmem cmaxmem pstate thr <<<"$raw"
  echo "GPU Name         :${name}"
  echo "Persistence Mode :${pm}"
  echo "Power Draw / Cap :${pdraw} /${plim} (default:${pdef}, range:${pmin}..${pmax})"
  echo "Temperature      :${temp} C"
  echo "Graphics Clock   :${cgr} (max:${cmaxgr})"
  echo "Memory Clock     :${cmem} (max:${cmaxmem})"
  echo "P-State / Throt  :${pstate} /${thr}"
  echo "nvidia-powerd    : $(check_powerd)"
  if ! supports_power_limit; then
    echo "Power-Limit Note : Firmware reports power.limit=[N/A] (Dynamic Boost managed via nvidia-powerd up to${pmax})."
  fi

  if [[ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
    echo "CPU Governor     : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) (no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo 'N/A'))"
  fi
  if command -v sysctl >/dev/null 2>&1; then
    echo "VM Sysctls       : swappiness=$(sysctl -n vm.swappiness 2>/dev/null || echo N/A) dirty_ratio=$(sysctl -n vm.dirty_ratio 2>/dev/null || echo N/A) dirty_bg_ratio=$(sysctl -n vm.dirty_background_ratio 2>/dev/null || echo N/A)"
  fi
  echo "THP Enabled      : $(get_thp_mode)"

  local irq_summary=""
  for irq in $(get_nvidia_irqs); do
    local aff
    aff="$(cat "/proc/irq/${irq}/smp_affinity_list" 2>/dev/null || echo N/A)"
    irq_summary+="${irq}->cpus[${aff}] "
  done
  echo "NVIDIA GPU IRQs  : ${irq_summary:-none}"

  local memlock
  memlock="$(ulimit -l 2>/dev/null || echo unknown)"
  echo "ulimit -l (KiB)  : ${memlock}"
  if [[ "$memlock" != "unlimited" ]] && [[ "$memlock" =~ ^[0-9]+$ ]] && (( memlock < 65536 )); then
    echo "ulimit Note      : Low memlock (${memlock} KiB); consider raising /etc/security/limits.conf memlock for large pinned buffers."
  fi
  echo "Saved State File : ${STATE_FILE} ($( [[ -f "$STATE_FILE" ]] && echo present || echo absent ))"
  echo "Recommended Env  : export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
}

save_originals() {
  if [[ -f "$STATE_FILE" ]]; then
    return 0
  fi
  mkdir -p "$(dirname "$STATE_FILE")"
  local swap dirty dirty_bg thp gov irq_pairs=""
  swap="$(sysctl -n vm.swappiness 2>/dev/null || echo 60)"
  dirty="$(sysctl -n vm.dirty_ratio 2>/dev/null || echo 20)"
  dirty_bg="$(sysctl -n vm.dirty_background_ratio 2>/dev/null || echo 10)"
  thp="$(get_thp_mode)"
  gov="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo schedutil)"
  for irq in $(get_nvidia_irqs); do
    if [[ -r "/proc/irq/${irq}/smp_affinity_list" ]]; then
      irq_pairs+="${irq}:$(cat "/proc/irq/${irq}/smp_affinity_list") "
    fi
  done
  cat >"$STATE_FILE" <<EOF
ORIG_SWAPPINESS="${swap}"
ORIG_DIRTY_RATIO="${dirty}"
ORIG_DIRTY_BG_RATIO="${dirty_bg}"
ORIG_THP="${thp}"
ORIG_CPU_GOV="${gov}"
ORIG_GPU_IRQS="${irq_pairs% }"
EOF
  echo "[gpu_tune] Saved original settings -> ${STATE_FILE}"
}

print_sudo_hint() {
  local action="$1"
  local script_path
  script_path="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
  echo "[gpu_tune] Root privileges required for '${action}'. Inspect and run manually:"
  echo "  sudo bash \"${script_path}\" ${action}"
}

apply_tuning() {
  if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    print_sudo_hint "apply"
    exit 1
  fi
  save_originals

  local max_gr max_mem
  max_gr="$(nvidia-smi -i "$GPU_ID" --query-gpu=clocks.max.gr --format=csv,noheader,nounits | tr -d ' ')"
  max_mem="$(nvidia-smi -i "$GPU_ID" --query-gpu=clocks.max.mem --format=csv,noheader,nounits | tr -d ' ')"

  echo "[gpu_tune] Enabling GPU persistence mode (-pm 1)..."
  nvidia-smi -i "$GPU_ID" -pm 1

  if supports_power_limit; then
    echo "[gpu_tune] Setting power limit (-pl ${TARGET_PL}W)..."
    nvidia-smi -i "$GPU_ID" -pl "${TARGET_PL}" || echo "[gpu_tune] WARN: -pl unsupported by VBIOS."
  else
    echo "[gpu_tune] power.limit=[N/A] on this laptop VBIOS; relying on nvidia-powerd Dynamic Boost."
  fi

  echo "[gpu_tune] Locking graphics clocks (-lgc ${MIN_GR_CLOCK},${max_gr})..."
  nvidia-smi -i "$GPU_ID" -lgc "${MIN_GR_CLOCK},${max_gr}" || echo "[gpu_tune] WARN: -lgc unsupported."

  nvidia-smi -i "$GPU_ID" -ac "${max_mem},${max_gr}" 2>/dev/null || echo "[gpu_tune] Note: -ac unsupported/deprecated on Ada laptop VBIOS; using -lgc only."

  if command -v nvidia-settings >/dev/null 2>&1 && [[ -n "${DISPLAY:-}" ]]; then
    nvidia-settings -a "[gpu:${GPU_ID}]/GPUPowerMizerMode=1" >/dev/null 2>&1 || echo "[gpu_tune] Note: GPUPowerMizerMode skipped (headless/Wayland)."
  fi

  if command -v cpupower >/dev/null 2>&1; then
    echo "[gpu_tune] Setting CPU governor to performance via cpupower..."
    cpupower frequency-set -g performance >/dev/null 2>&1 || true
  else
    for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
      [[ -w "$g" ]] && echo performance >"$g" || true
    done
  fi

  echo "[gpu_tune] Applying safe VM sysctls (swappiness=1, dirty_ratio=5, dirty_background_ratio=2)..."
  sysctl -w vm.swappiness=1 vm.dirty_ratio=5 vm.dirty_background_ratio=2 >/dev/null

  if [[ -w /sys/kernel/mm/transparent_hugepage/enabled ]]; then
    echo "[gpu_tune] Setting Transparent HugePages to never..."
    echo never >/sys/kernel/mm/transparent_hugepage/enabled || true
  fi

  for irq in $(get_nvidia_irqs); do
    if [[ -w "/proc/irq/${irq}/smp_affinity_list" ]]; then
      echo "[gpu_tune] Pinning NVIDIA IRQ ${irq} to P-cores (${PCORE_LIST})..."
      echo "$PCORE_LIST" >"/proc/irq/${irq}/smp_affinity_list" 2>/dev/null || echo "[gpu_tune] WARN: could not pin IRQ ${irq}."
    fi
  done

  ulimit -l >/dev/null 2>&1 || true
  print_status
}

reset_tuning() {
  if [[ "${EUID:-$(id -u)}" -ne 0 ]]; then
    print_sudo_hint "reset"
    exit 1
  fi
  echo "[gpu_tune] Resetting GPU clocks (-rgc / -rac)..."
  nvidia-smi -i "$GPU_ID" -rgc || true
  nvidia-smi -i "$GPU_ID" -rac 2>/dev/null || true

  if [[ -f "$STATE_FILE" ]]; then
    # shellcheck disable=SC1090
    source "$STATE_FILE"
    echo "[gpu_tune] Restoring saved OS parameters from ${STATE_FILE}..."
    sysctl -w \
      "vm.swappiness=${ORIG_SWAPPINESS:-60}" \
      "vm.dirty_ratio=${ORIG_DIRTY_RATIO:-20}" \
      "vm.dirty_background_ratio=${ORIG_DIRTY_BG_RATIO:-10}" >/dev/null || true
    if [[ -n "${ORIG_THP:-}" && "${ORIG_THP}" != "N/A" && -w /sys/kernel/mm/transparent_hugepage/enabled ]]; then
      echo "${ORIG_THP}" >/sys/kernel/mm/transparent_hugepage/enabled || true
    fi
    if [[ -n "${ORIG_CPU_GOV:-}" ]]; then
      if command -v cpupower >/dev/null 2>&1; then
        cpupower frequency-set -g "${ORIG_CPU_GOV}" >/dev/null 2>&1 || true
      fi
    fi
    for pair in ${ORIG_GPU_IRQS:-}; do
      local irq="${pair%%:*}"
      local aff="${pair#*:}"
      if [[ -n "$irq" && -n "$aff" && -w "/proc/irq/${irq}/smp_affinity_list" ]]; then
        echo "$aff" >"/proc/irq/${irq}/smp_affinity_list" 2>/dev/null || true
      fi
    done
    rm -f "$STATE_FILE"
  else
    echo "[gpu_tune] No saved state file at ${STATE_FILE}; GPU clocks reset only."
  fi
  print_status
}

case "$SUBCMD" in
  status)
    print_status
    ;;
  apply)
    apply_tuning
    ;;
  reset)
    reset_tuning
    ;;
  *)
    echo "Usage: $0 {status|apply|reset}" >&2
    exit 2
    ;;
esac
