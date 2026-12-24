"""Each subject's scale factors only (no marker calibration, no IK): the first step of code/pipeline/solve_ik.py calib()
with M2M_SCALE=segments. Settings from M2M_DATASET / M2M_ROOT; writes <M2M_IK_DIR>/<subject>_scale.json.
Run by compute.sh."""
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "code"))


def one(subj):
  from pipeline import config, solve_ik as S
  mm = config.marker_model(neck=config.NECK)
  names = [t for t in config.trials(S.NPZ) if config.subject_of(t) == subj]
  S.scale_subject(subj, mm, chk=S.static_check(subj, mm, names) if config.STATIC_CHECK else None)
  return subj


if __name__ == "__main__":
  from pipeline import config
  assert config.SCALE == "segments", "the profile must set scale = segments"
  os.makedirs(config.IK_DIR, exist_ok=True)
  subjects = sorted({config.subject_of(t) for t in config.trials(config.NPZ_DIR)})
  with mp.get_context("spawn").Pool(min(len(subjects), config.workers())) as pool:
    for i, s in enumerate(pool.imap_unordered(one, subjects), 1):
      print(f"{i}/{len(subjects)} {s}", flush=True)
