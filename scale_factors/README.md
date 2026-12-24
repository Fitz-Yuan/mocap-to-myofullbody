# Per-segment scale factors (Van Criekinge 2023)

How the `<subject>_scale.json` files were computed, kept here so that they can be made again from the C3D release alone.

    uv venv --python 3.10 .venv && uv pip install -r scale_factors/requirements.txt && uv pip install --no-deps -e .
    scale_factors/compute.sh RAW OUT [WORKERS]      # from the repository's root

RAW is the extracted release (`138_HealthyPiG/`, `50_StrokePiG/`), OUT a new folder. The files land in `OUT/scale/` and
are compared with `reference/` at the end (exit code 1 if anything differs).

| | |
|---|---|
| `compute.sh` | import the release, read and clean the markers, compute the factors, compare |
| `compute.py` | the factors only, without the marker calibration and the IK |
| `compare.py` | `python compare.py NEW_DIR [REFERENCE_DIR]` |
| `reference/` | the 188 files the combined models were built with |
| `requirements.txt` | the package versions used |
| `code/` | frozen copy of the code that computed them |

`code/` is the working tree of `mocap-to-myofullbody_yifei` (commit ceb0dec plus its uncommitted changes), copied 2026-12-24.
It is separate from the repository's own `mocap2myo/` and `pipeline/` on purpose: the two read the marker set, the
static trials and the subjects' table differently, so mixing them could change the factors. Do not edit it.
`code/mocap2myo/assets` links to the repository's model files: a change to those changes the factors.

The method is in `code/mocap2myo/scaling.py`; the settings in `code/datasets/vancriekinge2023_{healthy,stroke}.toml`.
The factors hold no body mass; the main pipeline adds it (`M2M_MODEL_MASS=subject`).

To use the files: copy them to `<study root>/ik/` before `mocap2myo run` with `M2M_SCALE=segments`.
