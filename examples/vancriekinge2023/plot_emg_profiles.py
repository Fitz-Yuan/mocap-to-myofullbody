"""Gait-cycle profiles: EMG vs Myodyssey's activations vs static optimisation, per muscle, for able-bodied adults and
for the paretic / non-paretic side of the stroke survivors (the side opposite the lesion). Each trial's curve is scaled
to its own peak (EMG amplitude has no absolute meaning: the comparison is of timing and shape); mean over trials, band
= interquartile range; numbers = median correlation of the cycle curves with the EMG."""
import csv, sys
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import os
D = os.environ.get('VC_DATA', os.path.expanduser('~/data/vancriekinge2023'))
T = os.path.join(D, 'myodyssey_track')
OUT = sys.argv[1]
lesion = {r['Subject']: r['Lesion'] for r in csv.DictReader(open(os.path.join(D, 'anthropometrics.csv')))}
P = {}
for g in ('sacr', 'psis'):
  z = np.load(f'{T}/emg_{g}_profiles.npz')
  P.update({k: z[k] for k in z.files})
MUS = [('ERS', 'erector spinae'), ('RF', 'rectus femoris'), ('VL', 'vastus lateralis'), ('ST', 'semitendinosus'),
       ('BF', 'biceps femoris'), ('TA', 'tibialis anterior'), ('GAS', 'gastrocnemius')]
COLS = [('able-bodied', None), ('stroke, paretic side', 'paretic'), ('stroke, non-paretic side', 'non-paretic')]
SRC = [('emg', 'EMG', '#222222'), ('myodyssey', 'Myodyssey (tracking)', '#d1495b'), ('static_optimisation', 'static optimisation', '#2e86ab')]
def group(trial, side):
  s = trial.split('_')[0]
  if s.startswith('SUBJ'):
    return 'able-bodied'
  par = {'L': 'R', 'R': 'L'}.get(lesion.get(s, ''))
  if par is None:
    return None
  return 'stroke, paretic side' if side == par else 'stroke, non-paretic side'
curves = {}
for k, v in P.items():
  trial, ch, src = k.split('|')
  code = ch.replace('Voltage.', '')
  side, mus = code[0], code[1:]
  g = group(trial, side)
  if g is None or not np.isfinite(v).all() or v.max() <= 0:
    continue
  curves.setdefault((g, mus, src), {})[(trial, side)] = v / v.max()
fig, axs = plt.subplots(len(MUS), len(COLS), figsize=(12.5, 15), dpi=110, sharex=True, sharey=True)
x = np.linspace(0, 100, 100)
for i, (mus, mname) in enumerate(MUS):
  for j, (g, _) in enumerate(COLS):
    ax = axs[i, j]
    emg = curves.get((g, mus, 'emg'), {})
    txt = []
    for src, lab, col in SRC:
      c = curves.get((g, mus, src), {})
      keys = [k for k in c if k in emg]
      if not keys:
        continue
      Y = np.array([c[k] for k in keys])
      ax.plot(x, Y.mean(0), color=col, lw=1.8 if src != 'emg' else 2.2, label=lab if i == 0 and j == 0 else None)
      q1, q3 = np.percentile(Y, [25, 75], axis=0)
      ax.fill_between(x, q1, q3, color=col, alpha=0.12, lw=0)
      if src != 'emg':
        r = np.median([np.corrcoef(c[k], emg[k])[0, 1] for k in keys])
        txt.append((f"{'Myodyssey' if src == 'myodyssey' else 'static opt.'} r {r:.2f}", col))
    for t_i, (t, col) in enumerate(txt):
      ax.text(0.98, 0.95 - 0.13 * t_i, t, transform=ax.transAxes, ha='right', va='top', fontsize=8, color=col)
    n = len(emg)
    if i == 0:
      ax.set_title(g, fontsize=11)
    if j == 0:
      ax.set_ylabel(f'{mname}\n(scaled to peak)', fontsize=9)
    ax.text(0.02, 0.95, f'n={n}', transform=ax.transAxes, ha='left', va='top', fontsize=7, color='0.4')
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_ylim(0, 1.05)
for ax in axs[-1]:
  ax.set_xlabel('gait cycle (%), foot strike to foot strike')
fig.legend(loc='upper center', ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.995))
fig.suptitle('Muscle activity over the gait cycle: EMG vs Myodyssey tracking vs static optimisation (MyoFullBody)', y=1.012, fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.985))
fig.savefig(OUT, bbox_inches='tight')
print(OUT)
