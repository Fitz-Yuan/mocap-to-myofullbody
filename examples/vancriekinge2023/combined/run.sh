#!/bin/bash
# Subject models with their own segment lengths and body mass, and the trials' motions, moments and muscles. README.md here.
#   examples/vancriekinge2023/combined/run.sh RAW OUT [WORKERS]
# RAW: the C3D release (138_HealthyPiG_10.05/, 50_StrokePiG/); OUT: a new folder.
set -e
X=$(cd "$(dirname "$0")" && pwd); C=$(cd "$X/../../.." && pwd)
RAW=$(realpath "${1:?RAW}"); OUT=$(realpath -m "${2:?OUT}"); W=${3:-12}
PY=${PY:-$C/.venv/bin/python}
[ -e "$OUT" ] && { echo "$OUT exists: give a new folder"; exit 1; }
[ -d "$RAW/138_HealthyPiG_10.05" ] && [ -d "$RAW/50_StrokePiG" ] || { echo "$RAW: no 138_HealthyPiG_10.05/ and 50_StrokePiG/"; exit 1; }
for v in $(compgen -e M2M_ || true); do unset "$v"; done   # only the settings below
export PYTHONPATH=$C OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export M2M_MODEL=myofullbody M2M_POST=1 M2M_SCALE=segments M2M_MODEL_MASS=subject M2M_BODY_MASS=table
cd "$C"
mkdir -p "$OUT/myofullbody"; ln -s "$RAW" "$OUT/raw"; cp "$X/body_mass.csv" "$OUT/anthropometrics.csv"
for g in sacr psis; do
  export M2M_DATASET=$C/datasets/vancriekinge2023_$g.toml M2M_ROOT=$OUT/$g
  P=(--dataset "$M2M_DATASET" --root "$M2M_ROOT")
  mkdir -p "$OUT/$g/ik"; cp scale_factors/reference/*_scale.json "$OUT/$g/ik/"   # used as they are, not computed again
  "$PY" -m mocap2myo.cli run "${P[@]}" --muscles --workers "$W"
  "$PY" pipeline/validate/pig_compare.py
  "$PY" -m mocap2myo.cli export subjects "$OUT/$g/export" "${P[@]}"
  "$PY" "$X/package.py" "$OUT/myofullbody"
  for d in "$OUT/$g"/export/*/; do cp "$d"{model.xml,scale.json,markers.csv} "$OUT/myofullbody/$(basename "$d")/"; done
done
unset M2M_DATASET M2M_ROOT
"$PY" "$X/trials.py" "$OUT"
"$PY" "$X/summary.py" "$OUT" | tee "$OUT/summary.txt"
"$PY" "$X/verify.py" "$OUT" | tee "$OUT/verify.txt"
