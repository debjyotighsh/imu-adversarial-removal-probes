"""External validation on USC-HAD (run_uschad_validation.ps1; predictions frozen in protocol_frozen_uschad.txt).

For U1 (ambulatory) and U2 (all twelve activities), both with walk held out: the same B1 / B2 / P table and lambda-choice use case
as protocol_validation_report.py, then the predictions P1-P3 and P5-P7, each evaluated exactly as frozen:
  P1 headroom (p0_best - c >= 0.05) and checklist verdict 'recoverable' (selected best-of-three rho < 10 %)
  P2 some lambda >= 0.25 where the discriminator's raw training accuracy (seed mean) is within 0.05 of the majority-class rate
     of the training pool AND the best-of-three reduction there is under 10 %
  P3 selected linear rho >= selected best-of-three rho
  P5 at lambda = 1, G = best-of-three - held-out discriminator (balanced, seen/seen) > 0.25 on average, 95 % t interval > 0
  P6 at lambda = 1, |best-of-three - matched fresh head| <= 0.05 (seed mean)
  P7 at lambda = 1, best of six - best of three <= 0.02 (seed mean)
    python uschad_report.py
"""
import numpy as np
from scipy import stats

import protocol_validation_report as V

NPZ = {'validate_uschad_amb': r'har_cache\uschad_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz',
       'validate_uschad_all': r'har_cache\uschad_hz50_w2.56_ov0.5_gap1_min4_acts-all.npz'}
CONDS = [('U1 USC-HAD ambulatory', 'validate_uschad_amb', 'activity', 'probe_activity', 'disc_act_acc', 1 / 3, None),
         ('U2 USC-HAD all twelve', 'validate_uschad_all', 'activity', 'probe_activity', 'disc_act_acc', 1 / 11, None)]
EXTRA = ['x_svm', 'x_hgb', 'x_mlpw']


def tci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return m, m - h, m + h


def majority(npz, held='walk'):
    a = np.load(npz, allow_pickle=True)['y_activity']
    a = a[a != held]
    _, n = np.unique(a, return_counts=True)
    return n.max() / n.sum()


rows = [x for x in (V.analyse(c) for c in CONDS) if x]
if not rows:
    raise SystemExit('no USC-HAD results yet')
V.show(rows, 'USC-HAD external validation (rule and predictions frozen before the runs)')
V.show_use(rows, 'USC-HAD')
print('\nPredictions (protocol_frozen_uschad.txt):')
for cond, a in zip(CONDS, rows):
    name, d = cond[0], cond[1]
    r = V.load(d)
    ks = V.lams(r)
    L = np.array([float(k.split('=')[1]) for k in ks])
    full = V.curves(r, 'probe_activity')
    S = V.best(full)
    c = cond[5]
    maj = majority(NPZ[d])
    disc_raw = np.array([r[k].get('disc_act_acc', (np.nan, 0))[0] for k in ks])
    rho_best = 100 * (np.nanmean(S[:, 0]) - np.nanmean(S, axis=0)) / (np.nanmean(S[:, 0]) - c)
    p1 = a['head'] >= 0.05 and a['vp'] == 'recoverable'
    hits = [float(L[i]) for i in range(len(L)) if L[i] >= 0.25 and abs(disc_raw[i] - maj) <= 0.05 and rho_best[i] < 10]
    p2 = bool(hits)
    p3 = a['prot_lin'] >= a['prot']
    v1 = r[ks[int(np.argmin(abs(L - 1)))]]
    b3 = np.nanmax(np.stack([np.array(v1.get(f'probe_activity{fs}_tc_seen_seen_raw', [np.nan]), float)
                             for fs in ('', '_mlp', '_knn')]), 0)
    disc = np.array(v1.get('disc_act_heldout_tc_seen_seen_raw', [np.nan]), float)
    mf = np.array(v1.get('disc_act_matched_fresh_tc_seen_seen_raw', [np.nan]), float)
    ex = [np.array(v1[f'probe_activity_tc_seen_seen_{x}_raw'], float) for x in EXTRA if f'probe_activity_tc_seen_seen_{x}_raw' in v1]
    b6 = np.nanmax(np.stack([b3] + ex), 0) if ex else np.full_like(b3, np.nan)
    G = tci(b3 - disc)
    p5 = G[0] > 0.25 and G[1] > 0
    p6 = abs(np.nanmean(b3 - mf)) <= 0.05
    p7 = np.nanmean(b6 - b3) <= 0.02
    print(f'{name}: c={c:.3f} majority={maj:.3f} p0_best={np.nanmean(S[:, 0]):.3f} headroom={a["head"]:.3f} '
          f'selected rho best={a["prot"]:.1f}% lin={a["prot_lin"]:.1f}%  B1={a["b1"]:.1f} B2={a["b2"]:.1f}')
    print('   lambda      ' + ' '.join(f'{x:>7g}' for x in L))
    print('   disc raw    ' + ' '.join(f'{x:7.3f}' for x in disc_raw))
    print('   rho best %  ' + ' '.join(f'{x:7.1f}' for x in rho_best))
    print(f'   P1 {"HELD" if p1 else "FAILED"}  P2 {"HELD" if p2 else "FAILED"} (lambdas {hits})  P3 {"HELD" if p3 else "FAILED"}')
    print(f'   lambda=1: best3 {np.nanmean(b3):.3f}  disc held-out {np.nanmean(disc):.3f}  G {G[0]:.3f} [{G[1]:.3f}, {G[2]:.3f}]  '
          f'matched fresh {np.nanmean(mf):.3f}  best6-best3 {np.nanmean(b6 - b3):.4f}')
    print(f'   P5 {"HELD" if p5 else "FAILED"}  P6 {"HELD" if p6 else "FAILED"}  P7 {"HELD" if p7 else "FAILED"}')
