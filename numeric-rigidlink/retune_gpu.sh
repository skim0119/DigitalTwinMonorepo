#!/usr/bin/env bash
# Run with the project's Python environment activated on the GPU host.
set -euo pipefail
cd "$(dirname "$0")"
data="../data/calibration/arm_v2_after_hx711fix_retune_20261213/mean"
output="../data/numerical/rigidlink/retune-$(date -u +%Y%m%dT%H%M%SZ)"
for path in "$data"/run{1..5} "$data"/validation/run6; do
    test -s "$path.csv" && test -s "$path.json" || { echo "Missing $path pair" >&2; exit 1; }
done
devices=(--device cuda:0)
for arg in "$@"; do
    if [[ $arg == --device || $arg == --device=* ]]; then devices=(); fi
done
python fit.py --config configs/case13.json --data "$data" --output "$output" "${devices[@]}" "$@"
python evaluate_retune.py "$data/validation" "$output/best-config.json" \
    --settings "$output/settings.json" | tee "$output/validation.json"
