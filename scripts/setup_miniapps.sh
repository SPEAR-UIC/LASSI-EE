#!/usr/bin/env bash
# Stage the merged miniApp sources where the pipeline notebook expects them.
#
# For miniApps (make_script = True), LASSI_power_pipeline_v3.ipynb reads and
# rebuilds the app inside generated_codes/Miniapps/<app>/, overwriting the
# working kernel file with each candidate. Before every trial it restores the
# working file from a clean "*_orig_merged.*" copy. This script creates that
# layout from the pristine sources in source_codes/Miniapps/.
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

stage_xsbench cuda cu
stage_xsbench hip cpp
cp -n -p "$SRC/XSBench/LICENSE" "$DST/XSBench/LICENSE" 2>/dev/null || true

echo
echo "XSBench staged under $DST/XSBench."
echo "miniMDock is not yet included in this repository (see source_codes/Miniapps/README.md)."
