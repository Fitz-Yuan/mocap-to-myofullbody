"""The Van Criekinge et al. 2023 dataset profiles: trial and static naming."""
import re

import pytest

try:
  import tomllib
except ModuleNotFoundError:  # Python 3.10
  import tomli as tomllib


@pytest.mark.parametrize("prof,trial,want", [
    ("sacr", "138_HealthyPiG_10.05/SUBJ01/SUBJ1 (3).c3d", "SUBJ01_3"),
    ("psis", "138_HealthyPiG_10.05/SUBJ120/SUBJ120 (2).c3d", "SUBJ120_2"),
    ("psis", "50_StrokePiG/TVC04/BWA_6.c3d", "TVC04_6"),
    ("psis", "50_StrokePiG/TVC29/BWA 02.c3d", "TVC29_2"),
    ("psis", "50_StrokePiG/TVC47/BWA (3).c3d", "TVC47_3"),
    ("psis", "50_StrokePiG/TVC57/BWA.c3d", "TVC57_BWA"),
    ("psis", "50_StrokePiG/TVC47/BWA (0).c3d", None),     # its static
    ("sacr", "138_HealthyPiG_10.05/SUBJ01/SUBJ1 (0).c3d", None),  # a static
    ("sacr", "138_HealthyPiG_10.05/SUBJ120/SUBJ120 (2).c3d", None),  # the other profile's
])
def test_profile_trial_names(prof, trial, want):
  p = tomllib.load(open(f"datasets/vancriekinge2023_{prof}.toml", "rb"))["naming"]
  m = re.fullmatch(p["trial_regex"], trial)
  assert (p["trial_name"].format(**m.groupdict()) if m else None) == want


@pytest.mark.parametrize("prof,static,subject", [
    ("sacr", "138_HealthyPiG_10.05/SUBJ01/SUBJ1 (0).c3d", "SUBJ01"),
    ("sacr", "138_HealthyPiG_10.05/SUBJ11/SUBJ11 (0).c3d", None),  # another subject's file
    ("psis", "50_StrokePiG/TVC04/TVC-4 Cal 03.c3d", "TVC04"),
    ("psis", "50_StrokePiG/TVC47/BWA (0).c3d", "TVC47"),
    ("psis", "138_HealthyPiG_10.05/SUBJ120/SUBJ120 (0).c3d", None),
])
def test_profile_statics(prof, static, subject):
  p = tomllib.load(open(f"datasets/vancriekinge2023_{prof}.toml", "rb"))["naming"]
  m = re.fullmatch(p["static_regex"], static)
  assert (m.group("subject") if m else None) == subject
