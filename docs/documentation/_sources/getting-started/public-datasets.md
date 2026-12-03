(public-datasets)=
# From a public dataset

Three public motion datasets do not come as labelled marker recordings: BONES-SEED (motion solved onto each actor's skeleton, BVH), AMASS (SMPL+H body fits) and Gait120 (one TRC file per gait cycle). `mocap2myo import` turns each into study folders that the usual pipeline reads: the trials as TRC files, `anthropometrics.csv`, and the dataset profile from `datasets/` with every setting the dataset needs. From there it is the usual `mocap2myo run` (and the exports).

None of the data is redistributed here: download each dataset yourself, under its licence.

## BONES-SEED

Download from [huggingface.co/datasets/bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed) (gated; the BONES-SEED licence: neither the motion nor motion retargeted from it may be redistributed; credit "Motion Data by Bones Studio (https://bones.studio/)"): `metadata/`, `soma_shapes/soma_base_rig/` and `soma_proportional.tar.gz` (45 GB; read as one stream, it need not be extracted).

```bash
mocap2myo import bones-seed ~/datasets/BONES_SEED bones_studies --where content_props=0 --workers 16
mocap2myo run --dataset bones_studies/a000/a000.toml --gpu
```

The takes are those of `--takes LIST` (default: every take of the metadata), with `--where COLUMN=VALUE` only those whose metadata column has that value (`content_props=0`: the takes without props), without those of `--exclude LIST`. A list is a text file with one take per line, as the metadata's `filename` (`walk_forward_relax_003__A005`; `..._A005_M` is the provider's mirrored copy) or as the trial it becomes (`A005_walk-forward-relax-003`), or a CSV whose first column holds them (a header row and repeated names are skipped); `#` starts a comment. The takes are grouped into studies of whole actors (about 2.5 h of motion each; originals `a000`, ..., mirrored takes `b000`, ...; a rerun skips finished studies). Each take becomes 50 virtual markers on its own BVH skeleton (`markersets/soma_bvh.toml`), at 60 Hz. The subject is the actor (`A005`), and the mirrored takes are a subject of their own (`A005M`). There is no static trial: each subject is calibrated on quiet standing in 10 of its trials (`calib_max_trials`, upright ones: `calib_upright`), drawn from the subject's trials in the study.

`--calibration-takes LIST` names the trials each subject is calibrated on instead: they go into the study's `calibration_trials.txt` (the profile's `calib_trials`), and a subject listed there is calibrated on exactly those, whatever else the study holds. Those that are not among the chosen takes are converted for the calibration only; the study's `trials.txt` lists the others, the trials to export (`mocap2myo export motion OUT --dataset ... $(cat <study>/trials.txt)`).

To solve new takes of an actor with the calibration it already has in other studies (for example takes with a box or a chair after the flat-floor takes), pass `--calibration-from bones_studies`: each subject's `ik/<subject>_offsets.npz` is copied into the new study.

## AMASS

Download the SMPL+H parameters of the datasets you want from [amass.is.tue.mpg.de](https://amass.is.tue.mpg.de) (non-commercial research licence), and the SMPL body model (`SMPL_NEUTRAL.pkl`, [smpl.is.tue.mpg.de](https://smpl.is.tue.mpg.de), non-commercial research licence) into `SMPL_DIR/smpl/`. The markers are placed on the SMPL mesh by `mocap2myo/smpl.py` (numpy; no PyTorch, smplx or chumpy needed).

```bash
mocap2myo import amass ~/datasets/AMASS my_kit --clips clips.txt --smpl ~/body_models
mocap2myo run --dataset my_kit/my_kit.toml --gpu
```

`clips.txt` lists AMASS-relative clips, one per line (`KIT/3/walking_slow01_poses`). Every clip is SMPL's neutral body with the mean shape (the clips' own shape coefficients do not fit the neutral model), so the study has one subject, `mean`, with a static trial of the body standing, calibrated on 30 of the study's clips. `--calibration-from STUDY` takes that body's calibration from another study instead of making it again, so that one calibration serves several studies: make it once with `mocap2myo run --dataset STUDY/STUDY.toml --only read,markers,calib`. The SMPL step runs on `--workers` processes (default 8).

## Gait120

Download from figshare ([27677016](https://doi.org/10.6084/m9.figshare.27677016), CC BY 4.0; Boo et al. 2025, Scientific Data 12:1023): the zips `Gait120_001_to_010.zip` ... `Gait120_111_to_120.zip` and `Anthropometric_Data_Participants.xlsx`, into one folder. The zips are read in place (extracted `S###/` folders work too).

```bash
mocap2myo import gait120 ~/datasets/Gait120 gait120_studies
mocap2myo run --dataset gait120_studies/g001/g001.toml --gpu
```

The release stores each trial as one TRC file per gait cycle; consecutive cycles are joined into one trial file (the heel-strike frame two cycles share is kept once). Every task of the release is written (level walking, stair and slope ascent and descent, sit-to-stand and stand-to-sit; `--tasks StairAscent SlopeDescent ...` picks some), ten subjects per study (`g001` = S001-S010), with each subject's static trial (S015 has none) and its height and mass from the spreadsheet. A subject is calibrated on all of its trials in the study.

The stairs and the slope are not in the data: give their boxes as a scene table ({doc}`../pipeline/scenes`).

The take and clip lists, scene tables and settings of the Myodyssey training data (arXiv 2611.40448) are in Myodyssey's repository (`sources/`), with the recipes that turn these datasets into its training data (`docs/data.md`).
