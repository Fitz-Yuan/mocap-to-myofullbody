| Method | Ramp (Vicon): 0.3 s / 1.0 s | Applies to |
|---|---|---|
| The model's marker in the IK pose (this pipeline) | 13.7 / 11.6 mm | every gap |
| Rigid body fill, 3 neighbouring markers (Nexus; Smolka & Lukasik 2016) | 2.3 / 6.9 mm | 62 % of the samples |
| Cubic spline (Nexus spline fill) | 4.1 / 57.4 mm | 100 % of the samples |
| Low-dimensional Kalman smoother (Burke & Lasenby 2016) | 50.8 / 64.0 mm | 100 % of the samples |

Frames with every body marker (what the Kalman smoother learns from): ramp 23 % (median over trials, with the windows hidden).
