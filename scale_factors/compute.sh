#!/bin/bash
# The per-segment scale factors of Van Criekinge 2023, from the C3D release. README.md here.
#   scale_factors/compute.sh RAW OUT [WORKERS]
# RAW: the release (138_HealthyPiG/, 50_StrokePiG/); OUT: a new folder. Result: OUT/scale/<subject>_scale.json
set -e
Z=$(cd "$(dirname "$0")" && pwd)
RAW=$(realpath "${1:?RAW}"); OUT=$(realpath -m "${2:?OUT}"); N=${3:-8}
PY=${PY:-$Z/../.venv/bin/python}
for v in $(compgen -e M2M_ || true); do unset "$v"; done   # only the profiles' settings
export PYTHONPATH=$Z/code PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ -e "$OUT" ] && { echo "$OUT exists: give a new folder"; exit 1; }
cd "$Z/code"   # python -m takes the current folder first: not the repository's own mocap2myo
"$PY" -m mocap2myo.cli import vancriekinge2023 "$RAW" "$OUT"
mkdir -p "$OUT/scale"
for g in healthy stroke; do
  "$PY" -m mocap2myo.cli run --dataset "$OUT/$g/$g.toml" --only read,markers --workers "$N"
  M2M_DATASET=$OUT/$g/$g.toml IK_WORKERS=$N "$PY" "$Z/compute.py"
  cp "$OUT/$g"/ik/*_scale.json "$OUT/scale/"
done
"$PY" "$Z/compare.py" "$OUT/scale"
