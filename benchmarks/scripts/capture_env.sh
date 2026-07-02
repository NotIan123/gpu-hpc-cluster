#!/bin/bash
# capture_env.sh - Record full benchmark environment to JSON
# Run before every benchmark batch. Output is referenced by hash from result CSVs.
#
# Usage:
#   ./capture_env.sh                       # writes to stdout
#   ./capture_env.sh > results/env/X.json  # writes to file

set -u

json_str() {
    local val
    val=$(eval "$2" 2>&1 | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\n' ' ' | sed 's/[[:space:]]*$//')
    printf '  "%s": "%s"' "$1" "$val"
}

json_block() {
    local val
    val=$(eval "$2" 2>&1 | sed 's/\\/\\\\/g; s/"/\\"/g' | awk '{printf "%s\\n", $0}')
    printf '  "%s": "%s"' "$1" "$val"
}

echo "{"
json_str  "timestamp"        "date -u +%Y-%m-%dT%H:%M:%SZ"; echo ","
json_str  "hostname"         "hostname"; echo ","
json_str  "kernel"           "uname -a"; echo ","
json_str  "gcc_version"      "gcc --version | head -1"; echo ","
json_str  "nvcc_version"     "nvcc --version | grep release"; echo ","
json_str  "mpicc_version"    "mpicc --showme:version 2>&1 || mpicc --version | head -1"; echo ","
json_str  "mpi_cuda_aware"   "ompi_info 2>/dev/null | grep -i 'mpi extensions' | head -1"; echo ","
json_str  "nvidia_driver"    "nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1"; echo ","
json_block "nvidia_smi"      "nvidia-smi 2>/dev/null"; echo ","
json_block "lspci_nvidia"    "lspci 2>/dev/null | grep -i nvidia"; echo ","
json_block "lscpu"           "lscpu"; echo ","
json_str  "memtotal_kb"      "grep MemTotal /proc/meminfo | awk '{print \$2}'"; echo ","
json_block "slurm_sinfo"     "sinfo 2>/dev/null"; echo ","
json_str   "slurm_jobid"     "echo \${SLURM_JOB_ID:-not_in_slurm}"; echo ","
json_str   "slurm_nodelist"  "echo \${SLURM_JOB_NODELIST:-not_in_slurm}"; echo ","
json_str   "slurm_procid"    "echo \${SLURM_PROCID:-not_in_slurm}"; echo ","
json_str   "git_commit"      "git -C \$(dirname \$0) rev-parse HEAD 2>/dev/null || echo not_a_git_repo"; echo ","
json_str   "git_dirty"       "git -C \$(dirname \$0) diff --quiet 2>/dev/null && echo clean || echo dirty"; echo ","
json_str   "pwd"             "pwd"; echo ","
json_block "nvidia_clocks"   "nvidia-smi --query-gpu=clocks.current.sm,clocks.current.memory,clocks.max.sm,clocks.max.memory,clocks_throttle_reasons.active --format=csv 2>/dev/null"
echo ""
echo "}"
