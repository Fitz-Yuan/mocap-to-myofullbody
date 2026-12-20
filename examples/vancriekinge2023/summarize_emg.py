"""Table: Myodyssey's tracking activations vs static optimisation vs the net-moment baseline against the EMG, per
group (able-bodied / stroke), from compare_emg.py's outputs; and the tracking success per group."""
import collections
import json
import sys

import numpy as np

import os
T = os.path.join(os.environ.get('VC_DATA', os.path.expanduser('~/data/vancriekinge2023')), 'myodyssey_track')
files = sys.argv[1:] or [f'{T}/emg_sacr.json', f'{T}/emg_psis.json']
agg = collections.defaultdict(list)
ntr = collections.Counter()
for f in files:
  for t, v in json.load(open(f)).items():
    g = 'stroke' if t.startswith('TVC') else 'able-bodied'
    ntr[g] += 1
    for m in ('static_optimisation', 'myodyssey'):
      for ch, x in v[m].items():
        if isinstance(x, dict):
          for k in ('r0', 'shape_r', 'r_net', 'shape_r_net', 'lead_ms'):
            if x.get(k) is not None and np.isfinite(x[k]):
              agg[(g, m, ch.replace('Voltage.', '')[1:], k)].append(x[k])
ev = json.load(open(f'{T}/zero_shot_eval.json'))['per_clip']
ev = ev if isinstance(ev, list) else list(ev.values())
L = ['# Myodyssey (released terrain policy, no fine-tuning) on Van Criekinge 2023, MyoFullBody, standing-pose calibration\n']
for g, f in (('able-bodied', lambda c: c['clip'].startswith('SUBJ')), ('stroke', lambda c: c['clip'].startswith('TVC'))):
  x = [c for c in ev if f(c)]
  L.append(f"- tracking, {g}: {len(x)} clips ({sum(c['seconds'] for c in x) / 60:.1f} min), tracked within 0.15 m "
           f"{100 * np.mean([c['success_0.15m'] for c in x]):.1f} %, within 0.3 m {100 * np.mean([c['success_0.3m'] for c in x]):.1f} %, "
           f"mean body-position error (median over clips) {np.median([c['mpjpe_mm'] for c in x]):.0f} mm")
L.append('\nActivations against the EMG envelopes on the same frames (the recorded clips), median over trials. r: over the '
         'trial; cycle r: of the gait-cycle averaged curves. net: the net joint moment in the muscle\'s direction (the '
         'baseline a muscle model should beat).\n')
for g in ('able-bodied', 'stroke'):
  L.append(f'\n## {g} ({ntr[g]} trials)\n')
  L.append('| muscle | r Myodyssey | r static opt. | r net moment | cycle r Myodyssey | cycle r static opt. | cycle r net moment |')
  L.append('|---|---|---|---|---|---|---|')
  for ch in ('ERS', 'RF', 'VL', 'ST', 'BF', 'TA', 'GAS'):
    f = lambda m, k: np.median(agg[(g, m, ch, k)]) if agg[(g, m, ch, k)] else np.nan
    L.append(f"| {ch} | {f('myodyssey', 'r0'):.2f} | {f('static_optimisation', 'r0'):.2f} | {f('myodyssey', 'r_net'):.2f} | "
             f"{f('myodyssey', 'shape_r'):.2f} | {f('static_optimisation', 'shape_r'):.2f} | {f('myodyssey', 'shape_r_net'):.2f} |")
L.append('\nERS erector spinae, RF rectus femoris, VL vastus lateralis, ST semitendinosus, BF biceps femoris, TA tibialis '
         'anterior, GAS gastrocnemius (both heads); left and right channels together.')
open(f'{T}/SUMMARY_EMG.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
