# Example: Van Criekinge et al. 2023

138 able-bodied adults and 50 stroke survivors, barefoot walking, Vicon Plug-in-Gait, force plates, 14 EMG channels
(Sci Data 2023, doi:10.1038/s41597-023-02767-y; data CC0, figshare doi:10.6084/m9.figshare.c.6503791).

```bash
VC_DATA=~/data/vancriekinge2023 bash examples/vancriekinge2023/run_all.sh retarget
VC_DATA=~/data/vancriekinge2023 MYODYSSEY_REPO=... MYODYSSEY_PY=... MYODYSSEY_CKPT=.../terrain_policy.pt \
  bash examples/vancriekinge2023/run_all.sh myodyssey
```

`VC_DATA/raw/`: the figshare archives `138_HealthyPiG.zip` and `50_StrokePiG.zip` extracted.
Also needed: `mocap2myo models myoleg` (the MyoLeg model) and `pip install matplotlib` (the figures).

Dataset specifics:
- SUBJ1-117 wear one sacral marker instead of LPSI / RPSI: `datasets/vancriekinge2023_sacr.toml` with
  `plug_in_gait_sacr`; SUBJ118-138 and the stroke survivors: `datasets/vancriekinge2023_psis.toml`.
- Heights and masses (`datasets/vancriekinge2023_anthropometrics.csv`): able-bodied from the authors' MAT file
  (Supplementary Table 1 is in another order), SUBJ75 corrected; stroke from Supplementary Table 2.
- Static pose = the hip and knee flexion Vicon measured in the static trial (`static_pose = "c3d"`; stroke survivors
  do not stand upright); the static's knee markers (knee alignment device) are left out. Copied statics (SUBJ11, 45,
  58, 67, 69, 120) and SUBJ100's are not used.

| Script | |
|---|---|
| run_all.sh | the workflow |
| summarize_retargeting.py | summary and figure vs Vicon |
| drop_fingers.py | export without finger joints (Myodyssey's model) |
| compare_emg.py, summarize_emg.py, plot_emg_profiles.py | Myodyssey and static-optimisation activations vs EMG |
| [combined/](combined/README.md) | models with per-segment lengths and body mass, and the run on them |
