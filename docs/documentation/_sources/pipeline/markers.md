(stage-markers)=
# Marker conditioning

```{container} m2m-files
`pipeline/prepare_markers.py` · `mocap2myo/markerset.py` · `tasks/box_lift/box_fit.py` (box, shelf, platform, floor)
```

Brings every trial to one format: the marker set's body markers and, with the box-lifting task, the box's 6 markers and pose, the shelf and platform positions, and the floor height.

- Coordinates are turned to Z up.
- Mislabelled samples are dropped: a marker's distance to the steadiest markers on its own segment should stay nearly constant, and a sample that breaks this is treated as a wrong label.
- Missing pelvis markers are refilled from the other three, using the pelvis as a rigid body.
- Box: a template of its 6 markers is taken while the box rests in the template trial (`TEMPLATE_TRIAL`); each frame's box position and orientation come from a rigid (Kabsch) fit of that template.
- Shelf and floor: static markers, sorted by height.
- Labels of another naming are renamed through an alias set (below), and the four head markers of every trial are assigned by their front/back and left/right position.

```{container} m2m-io
**In** stage 1 trajectories, subject height and weight (`meta/anthropometrics.csv`)

**Out** `markers/` (`M2M_NPZ_DIR`)
```

## Other labels for the same markers

A recording whose labels differ from the marker set's names is mapped through an **alias set** (`[aliases.<name>]` in `mocap2myo/markersets/<set>.toml`, label → marker): the set whose names cover most of the trial's labels is used, if it covers more than the set's own names. An alias set may rename only a few markers; every other label keeps its own meaning (AnDyDataset's forearm wands, `LFRA` / `RFRA`, are Plug-in-Gait's `LFRM` / `RFRM`). Plug-in-Gait markers labelled live with a Motive skeleton template of ISB landmark names map onto Plug-in-Gait this way (`[aliases.ISB]`).
