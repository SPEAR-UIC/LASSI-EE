#!/usr/bin/env bash
# Stage the merged miniApp sources where the pipeline notebook expects them.
#
# For miniApps (make_script = True), LASSI_power_pipeline_v3.ipynb reads and
# rebuilds the app inside generated_codes/Miniapps/<app>/, overwriting the
# working kernel file with each candidate. Before every trial it restores the
# working file from a clean "*_orig_merged.*" copy. This script creates that
# layout from the pristine sources in source_codes/Miniapps/.
#
# miniMDock: the full application (host code, inputs, build system) is fetched
# from upstream (ORNL-PE/miniMDock, pinned commit) with git, and the merged
# kernels and Makefiles from source_codes/Miniapps/miniMDock/ are overlaid on it.
# This needs network access the first time.
#
# Usage (from the repository root):  bash scripts/setup_miniapps.sh
# Existing files in generated_codes/Miniapps/ are left untouched.
set -euo pipefail

cd "$(dirname "$0")/.."

SRC=source_codes/Miniapps
DST=generated_codes/Miniapps

stage_xsbench() {
    local api=$1 ext=$2
    local s="$SRC/XSBench/$api" d="$DST/XSBench/$api"
    mkdir -p "$d"
    for f in "$s"/*; do
        local t="$d/$(basename "$f")"
        if [[ -e "$t" ]]; then
            echo "skip (exists): $t"
        else
            cp -p "$f" "$t"
            echo "copied: $t"
        fi
    done
    if [[ ! -e "$d/Main_orig_merged.$ext" ]]; then
        cp -p "$s/Main.$ext" "$d/Main_orig_merged.$ext"
        echo "clean copy: $d/Main_orig_merged.$ext"
    fi
}

MINIMDOCK_URL=https://github.com/ORNL-PE/miniMDock.git
MINIMDOCK_COMMIT=5f95f30031c7150684d1e389806d602143d26566

stage_minimdock() {
    local s="$SRC/miniMDock" d="$DST/miniMDock"
    if [[ -e "$d" ]]; then
        echo "skip (exists): $d"
    else
        git clone --quiet "$MINIMDOCK_URL" "$d"
        git -C "$d" -c advice.detachedHead=false checkout --quiet "$MINIMDOCK_COMMIT"
        echo "cloned: $d (upstream $MINIMDOCK_COMMIT)"
        # Build files used in the experiments replace the upstream ones.
        cp -p "$s/Makefile.Cuda" "$d/Makefile.Cuda"
        cp -p "$s/Makefile.Hip.Amd" "$d/Makefile.Hip.Amd"
        # Merged kernels: the clean copies, and the working files the pipeline
        # refactors and rebuilds (it restores them from the clean copies every trial).
        cp -p "$s/device/cuda/kernels_orig_merged.cu" "$d/device/cuda/kernels_orig_merged.cu"
        cp -p "$s/device/cuda/kernels_orig_merged.cu" "$d/device/cuda/kernels.cu"
        cp -p "$s/device/hip/kernels_orig_merged.cpp" "$d/device/hip/kernels_orig_merged.cpp"
        cp -p "$s/device/hip/kernels_orig_merged.cpp" "$d/device/hip/kernels.cpp"
        echo "overlaid merged kernels and Makefiles from $s"
    fi
}

stage_xsbench cuda cu
stage_xsbench hip cpp
cp -n -p "$SRC/XSBench/LICENSE" "$DST/XSBench/LICENSE" 2>/dev/null || true
stage_minimdock

echo
echo "XSBench and miniMDock staged under $DST."
