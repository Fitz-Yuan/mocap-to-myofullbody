"""Summary of the full run (final/<version>/<model>_<group>): QA, agreement with Vicon Plug-in-Gait per
group, exported clips, flagged subjects; writes final/SUMMARY.md, final/summary.json and a figure."""
import json, os, glob, collections, sys
import numpy as np
F = os.path.join(os.environ.get('VC_DATA', os.path.expanduser('~/data/vancriekinge2023')), 'final')
FIG = sys.argv[1] if len(sys.argv) > 1 else os.path.join(F, 'offsets_vs_vicon.png')
V, M, G = ('standing_pose', 'upright'), ('myofullbody', 'myoleg'), ('sacr', 'psis')
Q = ['hip flexion', 'knee flexion', 'ankle dorsiflexion', 'hip adduction', 'hip extension moment', 'knee extension moment', 'ankle plantarflexion moment', 'hip power', 'knee power', 'ankle power']
grp = lambda s: 'stroke' if s.startswith('TVC') else 'able-bodied'
out, per_subject = {}, {}
for v in V:
  for m in M:
    off = collections.defaultdict(lambda: collections.defaultdict(list)); rs = collections.defaultdict(list)
    qa = collections.Counter(); clips = dict(n=0, s=0.0, dropped=0, trials=0)
    merr = collections.defaultdict(list); emgd = collections.defaultdict(list)
    for g in G:
      root = f'{F}/{v}/{m}_{g}'
      pc = json.load(open(f'{root}/kin/pig_compare.json'))['per_trial'] if os.path.exists(f'{root}/kin/pig_compare.json') else {}
      for t, d in pc.items():
        s = t.split('_')[0]
        for k, x in d.items():
          q = k.rsplit(' ', 1)[0]
          if q in Q:
            off[s][q].append(x['offset']); rs[(grp(s), q)].append(x['r'])
      rep = json.load(open(f'{root}/ik/report.json')) if os.path.exists(f'{root}/ik/report.json') else {}
      for t, r in rep.items():
        gr = r.get('grades', {}).values()
        qa[(grp(t), 'FAIL' if 'FAIL' in gr else 'WARN' if 'WARN' in gr else 'PASS')] += 1
      qaj = f'{root}/ik/qa.json'
      if os.path.exists(qaj):
        for t, r in json.load(open(qaj)).items():
          if isinstance(r, dict) and 'frame_rms_mm' in r:
            merr[grp(t)].append((r['marker_err_body_mm'][0], r['frame_rms_mm'][0], r['frame_max_mm'][0]))
      ej = f'{root}/kin/muscles/emg_compare.json'
      if os.path.exists(ej):
        for t, r in json.load(open(ej))['per_trial'].items():
          for ch, x in r.items():
            if isinstance(x, dict):
              for k in ('r0', 'r_net', 'shape_r', 'shape_r_net'):
                if x.get(k) is not None:
                  emgd[(grp(t), ch.replace('Voltage.', '')[1:], k)].append(x[k])
      ix = f'{F}/{v}/export/{m}/{g}/index.json'
      if os.path.exists(ix):
        I = json.load(open(ix)); clips['n'] += len(I['clips']); clips['s'] += sum(c['seconds'] for c in I['clips'])
        clips['dropped'] += len(I.get('dropped', [])); clips['trials'] += len({c['trial'] for c in I['clips']})
    subj = {s: {q: float(np.mean(x)) for q, x in d.items()} for s, d in off.items()}
    per_subject[(v, m)] = subj
    tab = {}
    for gname in ('able-bodied', 'stroke'):
      for q in Q:
        x = [subj[s][q] for s in subj if grp(s) == gname and q in subj[s]]
        if x:
          tab[(gname, q)] = dict(n=len(x), med_abs=float(np.median(np.abs(x))), mean=float(np.mean(x)), sd=float(np.std(x)),
                                 r=float(np.median(rs[(gname, q)])))
    me = {g_: dict(n=len(x), resid_med_mm=float(np.median([y[0] for y in x])), frame_rms_med_mm=float(np.median([y[1] for y in x])),
                   frame_max_med_mm=float(np.median([y[2] for y in x])), rms_under_20=float(np.mean([y[1] < 20 for y in x])),
                   max_under_40=float(np.mean([y[2] < 40 for y in x]))) for g_, x in merr.items()}
    em = {f'{g_}|{ch}|{k}': float(np.nanmedian(x)) for (g_, ch, k), x in emgd.items() if np.isfinite(x).any()}
    out[(v, m)] = dict(table=tab, qa=dict(qa), clips=clips, marker=me, emg=em)
# flagged subjects
# static trials whose C3D has no Plug-in-Gait joint angles (checked on the figshare files)
no_angles = ['SUBJ100', 'SUBJ37', 'SUBJ77', 'SUBJ80', 'SUBJ99', 'TVC13', 'TVC28', 'TVC40', 'TVC42', 'TVC49', 'TVC51', 'TVC53', 'TVC54', 'TVC55', 'TVC57']
copied = ['SUBJ11', 'SUBJ45', 'SUBJ58', 'SUBJ67', 'SUBJ69', 'SUBJ120', 'SUBJ100']
L = []
L.append('# Van Criekinge et al. 2023 on MyoFullBody and MyoLeg: summary of the full run\n')
L.append('Offsets are ours minus Vicon Plug-in-Gait (the C3D model outputs), the mean over each subject\'s trials and '
         'sides, then the median of |offset| over subjects; r: median over trials. Moments in N m, angles in deg.\n')
for (v, m), d in out.items():
  L.append(f'\n## {v} / {m}\n')
  qa = d['qa']; c = d['clips']
  for gname in ('able-bodied', 'stroke'):
    n = sum(x for (g_, _), x in qa.items() if g_ == gname)
    L.append(f'- QA {gname}: ' + ', '.join(f"{k} {qa.get((gname, k), 0)}" for k in ('PASS', 'WARN', 'FAIL')) + f' of {n} trials')
  for gname, x in d['marker'].items():
    L.append(f"- IK marker error, {gname} ({x['n']} trials, medians): residual {x['resid_med_mm']:.1f} mm, frame RMS "
             f"{x['frame_rms_med_mm']:.1f} mm, frame max {x['frame_max_med_mm']:.1f} mm; trials whose median frame is within "
             f"OpenSim's guideline: RMS < 2 cm {100 * x['rms_under_20']:.0f} %, max < 4 cm {100 * x['max_under_40']:.0f} %")
  L.append(f"- motion clips (unrepaired, each with its quality verdict): {c['n']} from {c['trials']} trials, {c['s'] / 60:.1f} min\n")
  L.append('| quantity | able-bodied median abs offset (mean) | r | stroke median abs offset (mean) | r |')
  L.append('|---|---|---|---|---|')
  for q in Q:
    a, b = d['table'].get(('able-bodied', q)), d['table'].get(('stroke', q))
    f = lambda t: f"{t['med_abs']:.1f} ({t['mean']:+.1f})" if t else '-'
    L.append(f"| {q} | {f(a)} | {a['r']:.3f} | {f(b)} | {b['r']:.3f} |" if a and b else f'| {q} | - | - | - | - |')
L.append('\n## EMG vs static-optimisation activations (MyoFullBody; median over trials)\n')
L.append('r: correlation over the trial; profile r: of the gait-cycle averaged curves; net: the same for the net joint '
         "moment in the muscle's direction, the baseline a muscle model should beat\n")
for v in V:
  d = out[(v, 'myofullbody')]['emg']
  L.append(f'\n{v}\n')
  L.append('| muscle | able-bodied r / net | profile r / net | stroke r / net | profile r / net |')
  L.append('|---|---|---|---|---|')
  for ch in ('ERS', 'RF', 'VL', 'ST', 'BF', 'TA', 'GAS'):
    g = lambda gn, k: d.get(f'{gn}|{ch}|{k}')
    f = lambda x: '-' if x is None else f'{x:.2f}'
    L.append(f"| {ch} | {f(g('able-bodied', 'r0'))} / {f(g('able-bodied', 'r_net'))} | {f(g('able-bodied', 'shape_r'))} / "
             f"{f(g('able-bodied', 'shape_r_net'))} | {f(g('stroke', 'r0'))} / {f(g('stroke', 'r_net'))} | "
             f"{f(g('stroke', 'shape_r'))} / {f(g('stroke', 'shape_r_net'))} |")
L.append('\n## Flagged subjects\n')
L.append(f'- calibrated without a static trial (the folder\'s static is another subject\'s file, or has no pelvis markers): {", ".join(copied)}')
L.append(f'- static trial without Vicon joint angles (standing pose = upright in both versions): {", ".join(no_angles)}')
L.append('- Vicon reference itself doubtful: TVC35 left knee (Plug-in-Gait knee varus-valgus range 51 deg: knee-axis crosstalk)')
open(f'{F}/SUMMARY.md', 'w').write('\n'.join(L) + '\n')
json.dump({f'{v}/{m}': dict(table={f'{g}|{q}': t for (g, q), t in d['table'].items()}, qa={f'{g}|{k}': x for (g, k), x in d['qa'].items()},
                             clips=d['clips'], marker=d['marker'], emg=d['emg'])
           for (v, m), d in out.items()}, open(f'{F}/summary.json', 'w'), indent=1)
# figure: per-subject hip and knee flexion offsets, upright vs standing pose, MyoFullBody
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=110)
for ax, q in zip(axs, ('hip flexion', 'knee flexion')):
  for i, (gname, col) in enumerate((('able-bodied', '#4a7bb7'), ('stroke', '#c8553d'))):
    for j, v in enumerate(('upright', 'standing_pose')):
      S = per_subject[(v, 'myofullbody')]
      x = np.array([S[s][q] for s in S if grp(s) == gname and q in S[s]])
      pos = i * 2.6 + j
      ax.boxplot(x, positions=[pos], widths=0.7, showfliers=False, patch_artist=True,
                 boxprops=dict(facecolor=col, alpha=0.25 if v == 'upright' else 0.6, edgecolor=col), medianprops=dict(color=col))
      ax.scatter(pos + np.random.default_rng(0).uniform(-0.18, 0.18, len(x)), x, s=7, color=col, alpha=0.6, zorder=3)
  ax.axhline(0, color='0.5', lw=0.8)
  ax.set_xticks([0, 1, 2.6, 3.6]); ax.set_xticklabels(['able-bodied\nupright', 'able-bodied\nstanding pose', 'stroke\nupright', 'stroke\nstanding pose'], fontsize=8)
  ax.set_title(f'{q}: ours - Vicon (deg), one dot per subject', fontsize=10); ax.spines[['top', 'right']].set_visible(False)
fig.suptitle('MyoFullBody, all subjects: calibration with the upright assumption vs the measured standing pose', fontsize=10)
fig.tight_layout(); fig.savefig(FIG)
print('\n'.join(L)); print(FIG)
