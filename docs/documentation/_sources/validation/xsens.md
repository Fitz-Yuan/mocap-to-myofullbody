(xsens)=
# Against Xsens inertial capture

An Xsens MVN suit worn during the optical recording measures the same motion with different sensors (inertial units on the segments) and a different skeleton, so it shares none of the optical pipeline's error sources. `pipeline/validate/xsens.py` computes the same joint angles from MVN's exported anatomical points (knee and elbow flexion from the joint centres, trunk lean), resamples both to a common rate, aligns them in time (largest knee correlation within ±20 s) and compares correlation, mean offset and the RMS after removing it. Offsets come largely from the two skeletons' definitions (Xsens' elbow is about 20° straighter than the model's); the correlation and the RMS after the offset are the comparable part. Xsens has its own errors of several degrees, so this is supporting evidence, not ground truth.

## 13 people, industrial tasks (AnDyDataset)

Maurice et al. 2019 (*Int J Robot Res*; CC BY 4.0): 13 participants doing industry-like tasks (carrying loads, screwing at different heights, walking), Qualisys with Plug-in-Gait markers (120 Hz, processed at 60 Hz) and an Xsens MVN Link suit (240 Hz) at the same time; no static trial, so the calibration uses quiet standing from the trials (`datasets/andydata.toml`). One trial per participant (60–120 s):

```{include} ../_generated/xsens_andy.md
```

Two participants stand out: P2274's right elbow (r 0.69, offset −44°) and P5319's knees (RMS after the offset 14–16°); their causes are not yet traced. Long MVN exports store their frame count as a real number, which the common C3D reader rejects; the comparison reads those files directly.
