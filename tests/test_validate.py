"""The comparisons with Plug-in-Gait and EMG: channel sides, the frames whose moments are compared, the plate limit."""
import os
import subprocess
import sys

import numpy as np
import pytest

from pipeline.validate import emg_compare, pig_compare


def test_channel_side_from_its_muscles():
  assert emg_compare.channel_side("(recfem_r)", "Left") == "Right"
  assert emg_compare.channel_side("(gasmed_l|gaslat_l)", "Right") == "Left"
  assert emg_compare.channel_side("(recfem_r|recfem_l)", "Left") == "Left"  # mixed: the fallback


def test_moments_compared_only_with_one_foot_alone_on_a_plate():
  class F(dict):
    files = ["foot_source"]
  k = F(foot_source=np.array([[1, 0], [0, 1], [2, 1], [1, 1]], np.int8))
  assert pig_compare.clean(k, "l", 4).tolist() == [True, False, False, True]
  assert pig_compare.clean(k, "r", 4).tolist() == [False, True, True, True]


@pytest.mark.parametrize("value,want", [(None, "3.0"), ("8", "8.0"), ("0", "0.0"), ("-1", None)])
def test_plate_limit_setting(value, want):
  env = {k: v for k, v in os.environ.items() if k != "M2M_PIG_MAX_BW"}
  if value is not None:
    env["M2M_PIG_MAX_BW"] = value
  r = subprocess.run([sys.executable, "-c", "from pipeline.validate import pig_compare as p; print(p.MAX_PLATE_BW)"],
                     env=env, capture_output=True, text=True)
  assert (r.stdout.strip() == want) if want else (r.returncode != 0 and "M2M_PIG_MAX_BW" in r.stderr), r.stderr
