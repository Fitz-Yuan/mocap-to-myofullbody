#!/bin/bash
# Van Criekinge et al. 2023 (138 able-bodied adults, 50 stroke survivors) from the C3D files to MyoFullBody and MyoLeg,
# the comparisons with the dataset's Vicon Plug-in-Gait results and EMG, and Myodyssey's tracking. README.md here.
#
#   VC_DATA=~/data/vancriekinge2023 bash examples/vancriekinge2023/run_all.sh [retarget|myodyssey|all]
#
# VC_DATA/raw/                 the figshare archives 138_HealthyPiG.zip and 50_StrokePiG.zip extracted
# VC_DATA/anthropometrics.csv  datasets/vancriekinge2023_anthropometrics.csv (copied here if missing)
# Myodyssey (step "myodyssey"): MYODYSSEY_REPO (a clone of github.com/NJITBioDynamics/myodyssey), MYODYSSEY_PY (a Python
# with it installed), MYODYSSEY_CKPT (its released terrain_policy.pt), a GPU (GPU, default 0).
set -e
REPO=$(cd "$(dirname "$0")/../.." && pwd)
X=$REPO/examples/vancriekinge2023
D=${VC_DATA:?set VC_DATA}
W=${WORKERS:-12}
STEP=${1:-all}
cd "$REPO"
export OMP_NUM_THREADS=1
[ -f "$D/anthropometrics.csv" ] || cp datasets/vancriekinge2023_anthropometrics.csv "$D/anthropometrics.csv"

run_version() {  # version model group: every stage (no repair), comparisons, muscles, EMG, subject models, clips
  local v=$1 model=$2 g=$3 root=$D/final/$1/${2}_$3
  local envs="M2M_MODEL=$model M2M_POST=1"
  [ "$v" = upright ] && envs="$envs M2M_STATIC_POSE=neutral M2M_STATIC_EXCLUDE="
  mkdir -p "$root"; ln -sfn "$D/raw" "$D/final/$v/raw"; cp -f "$D/anthropometrics.csv" "$D/final/$v/"
  local P="--dataset datasets/vancriekinge2023_$g.toml --root $root"
  env $envs mocap2myo run $P --muscles --workers "$W"
  env $envs M2M_DATASET=datasets/vancriekinge2023_$g.toml M2M_ROOT=$root python pipeline/validate/pig_compare.py
  env $envs M2M_DATASET=datasets/vancriekinge2023_$g.toml M2M_ROOT=$root python pipeline/validate/emg_compare.py
  env $envs mocap2myo export subjects "$D/final/$v/subjects/$model" $P
  env $envs mocap2myo export motion "$D/final/$v/export/$model/$g" $P
}

if [ "$STEP" = retarget ] || [ "$STEP" = all ]; then
  # standing_pose: the profiles as they are (the recommended version); upright: the static pose taken as upright
  for v in standing_pose upright; do for model in myofullbody myoleg; do for g in sacr psis; do
    run_version $v $model $g
  done; done; done
  python "$X/summarize_retargeting.py" "$D/final/offsets_vs_vicon.png"
fi

if [ "$STEP" = myodyssey ] || [ "$STEP" = all ]; then
  : "${MYODYSSEY_REPO:?}" "${MYODYSSEY_PY:?}" "${MYODYSSEY_CKPT:?}"
  T=$D/myodyssey_track; mkdir -p "$T"
  for g in sacr psis; do  # the training-data recipe: repair at the clips' rate (50 fps, as Myodyssey's data)
    P="--dataset datasets/vancriekinge2023_$g.toml --root $D/final/standing_pose/myofullbody_$g"
    M2M_MODEL=myofullbody M2M_POST=1 M2M_REPAIR=1 M2M_EXPORT_FPS=50 mocap2myo run $P --only repair --workers "$W"
    M2M_MODEL=myofullbody M2M_POST=1 M2M_REPAIR=1 M2M_EXPORT_FPS=50 mocap2myo export motion "$T/export122/$g" $P --fps 50
    (cd "$MYODYSSEY_REPO" && "$MYODYSSEY_PY" "$X/drop_fingers.py" "$T/export122/$g" "$T/export82/$g")
  done
  cd "$MYODYSSEY_REPO"
  "$MYODYSSEY_PY" scripts/prepare_dataset.py "$T/data" "$T/export82/sacr" "$T/export82/psis" --workers "$W"
  export CUDA_VISIBLE_DEVICES=${GPU:-0} MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=${GPU:-0}
  "$MYODYSSEY_PY" scripts/evaluate.py "$MYODYSSEY_CKPT" --data "$T/data" --envs 256 --device cuda:0 --out "$T/zero_shot_eval.json"
  "$MYODYSSEY_PY" -c "import numpy as np;print('\n'.join(map(str,np.load('$T/data/motions.npz')['clip_names'])))" > "$T/clips_all.txt"
  split -l 100 "$T/clips_all.txt" "$T/clips_batch_"
  for b in "$T"/clips_batch_*; do
    "$MYODYSSEY_PY" scripts/play.py "$MYODYSSEY_CKPT" --data "$T/data" --clips $(cat "$b") --out "$T/play_zero_shot" --device cuda:0
  done
  cd "$REPO"
  for g in sacr psis; do
    M2M_MODEL=myofullbody M2M_DATASET=datasets/vancriekinge2023_$g.toml M2M_ROOT=$D/final/standing_pose/myofullbody_$g \
      python "$X/compare_emg.py" "$T/play_zero_shot" "$T/export82/$g/index.json" "$T/emg_$g.json"
  done
  python "$X/summarize_emg.py"
  python "$X/plot_emg_profiles.py" "$T/emg_vs_activation_gait_cycle.png"
fi
