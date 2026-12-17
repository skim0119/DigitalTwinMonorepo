#!/usr/bin/env bash
# Run on the host with the data package. No ROS, network or controller access.
set -euo pipefail
script_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$script_dir"/../.. && pwd)
cd "${1:-$root}"
python_bin=${PYTHON:-python3}
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.mpl}"
"$python_bin" - <<'PY'
from pathlib import Path
import hashlib
for row in Path('raw/SHA256SUMS').read_text().splitlines():
    digest, name = row.split()
    if hashlib.sha256((Path("raw") / name).read_bytes()).hexdigest() != digest:
        raise SystemExit("Recording checksum mismatch for " + name)
PY
"$python_bin" "$script_dir/check_recordings.py" | tee acquisition.log
"$python_bin" "$script_dir/export.py"
bash "$root/numeric-rigidlink/research/neural_material/build.sh"
"$python_bin" -u "$script_dir/analyze.py" | tee analysis.log
"$python_bin" -u "$script_dir/controls.py" | tee controls.log
"$python_bin" "$script_dir/summary.py" | tee summary.log
"$python_bin" "$script_dir/figures.py"
"$python_bin" "$script_dir/atlas.py"
"$python_bin" -u "$script_dir/validate.py" | tee validation.log
