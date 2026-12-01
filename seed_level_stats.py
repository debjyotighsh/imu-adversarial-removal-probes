"""
Seed-level effects for the second review (point 2.5), from the five-seed runs of run_review2.ps1 / run_review2b.ps1.

Seeds are the only independent replicates. Every quantity is computed per seed and then summarised across seeds as
mean, SD (n-1), a 95 % interval from the t distribution with n-1 degrees of freedom, and the standardised effect
d = mean / SD of the per-seed values. Lambda levels of one trained configuration are never pooled as replicates.

  A. probe adequacy (gait_experiment_output_v3_xprobe_*): best of the three headline probes (linear, MLP, k-NN) against
     the best of all six (adding RBF-SVM, gradient-boosted trees and the larger MLP); the probe-discriminator gap G with
     each; the reduction rho at the middle lambda and at lambda = 1 for the linear probe, the best of three and the best
     of six; the permuted-label controls (selectivity).
  B. held-back recordings (gait_experiment_output_v3_grpsplit_*): G and the probe level when whole subject x activity
     groups are held back, against the default segment split of A (same conditions, seeds and lambdas 0 and 1).

    python seed_level_stats.py            (prints the tables; --latex for LaTeX rows)
"""
import glob
import pickle
import sys

import numpy as np
from scipy import stats

CONDS = [  # name, xprobe dir, grouped-split dir, {factor: (probe stem, discriminator stem, chance)}
    ('HHAR', 'hhar', {'activity': ('probe_activity', 'disc_act', 1 / 3), 'device': ('probe_device', 'disc_dev', 1 / 2)}),
    ('RealWorld (full pool)', 'realworld_full', {'activity': ('probe_activity', 'disc_act', 1 / 3),
                                                 'position': ('probe_device', 'disc_dev', 1 / 6)}),
    ('MobiAct B (stairs)', 'mobiact_B', {'activity': ('probe_activity', 'disc_act', 1 / 2)}),
    ('MotionSense (ambulatory)', 'motionsense_amb', {'activity': ('probe_activity', 'disc_act', 1 / 3)}),
]
THREE = [('lin', ''), ('mlp', '_mlp'), ('knn', '_knn')]
EXTRA = ['x_svm', 'x_hgb', 'x_mlpw']
PERM = ['xperm_lr', 'xperm_mlp', 'xperm_knn', 'xperm_svm', 'xperm_hgb', 'xperm_mlpw']
LATEX = '--latex' in sys.argv


def load(d):
    f = [p for p in glob.glob(d + '/*.pkl') if 'segdetail' not in p and 'dynamics' not in p]
    return pickle.load(open(f[0], 'rb')) if f else None


def summ(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    m, s = x.mean(), x.std(ddof=1) if n > 1 else np.nan
    h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n) if n > 1 else np.nan
    d = m / s if n > 1 and s > 0 else np.nan
    return dict(n=n, mean=m, sd=s, lo=m - h, hi=m + h, d=d)


def fmt(r, scale=1.0, dec=3):
    return (f"{r['mean'] * scale:.{dec}f} [{r['lo'] * scale:.{dec}f}, {r['hi'] * scale:.{dec}f}]  SD {r['sd'] * scale:.{dec}f}"
            f"  d={r['d']:.1f}  n={r['n']}")


def per_seed(r, lam, stem, cell='seen_seen'):
    """{family: per-seed array} at one lambda, the three headline probes and the three extra families"""
    v = r[f'lambda={lam:g}'] if f'lambda={lam:g}' in r else r[f'lambda={lam}']
    out = {}
    for name, fs in THREE:
        out[name] = np.array(v.get(f'{stem}{fs}_tc_{cell}_raw', [np.nan]), float)
    for x in EXTRA + PERM:
        if f'{stem}_tc_{cell}_{x}_raw' in v:
            out[x] = np.array(v[f'{stem}_tc_{cell}_{x}_raw'], float)
    return out


def lambdas(r):
    return sorted(float(k.split('=')[1]) for k in r)


rows = []
print('=' * 110)
print('A. Probe adequacy and selectivity (five seeds; values are balanced accuracies or differences of them)')
for cname, tag, factors in CONDS:
    r = load('gait_experiment_output_v3_xprobe_' + tag)
    if r is None:
        print(f'{cname}: no results yet')
        continue
    lams = lambdas(r)
    for fname, (stem, dstem, c) in factors.items():
        P = {lam: per_seed(r, lam, stem) for lam in lams}
        disc = {lam: np.array(r[f'lambda={lam:g}'].get(f'{dstem}_heldout_tc_seen_seen_raw', [np.nan]), float) for lam in lams}
        best3 = {lam: np.nanmax(np.stack([P[lam][k] for k, _ in THREE]), 0) for lam in lams}
        have6 = all(x in P[lams[0]] for x in EXTRA)
        best6 = {lam: np.nanmax(np.stack([P[lam][k] for k, _ in THREE] + [P[lam][x] for x in EXTRA]), 0) for lam in lams} if have6 else None
        print(f'\n{cname}, {fname} (chance {c:.3f}); lambdas {lams}')
        for lam in lams:
            print(f'  lambda={lam:g}: best of three {fmt(summ(best3[lam]))}')
            if have6:
                print(f'            best of six   {fmt(summ(best6[lam]))}')
                print(f'            six minus three {fmt(summ(best6[lam] - best3[lam]))}')
                fam = max(EXTRA, key=lambda x: np.nanmean(P[lam][x]))
                print(f'            strongest extra family on average: {fam} ({np.nanmean(P[lam][fam]):.3f})')
            if not np.all(np.isnan(disc[lam])):
                print(f'            G (best of three - held-out discriminator) {fmt(summ(best3[lam] - disc[lam]))}')
                if have6:
                    print(f'            G (best of six   - held-out discriminator) {fmt(summ(best6[lam] - disc[lam]))}')
            perm = [x for x in PERM if x in P[lam]]
            if perm:
                pm = np.nanmean(np.stack([P[lam][x] for x in perm]), 0)
                print(f'            permuted-label probes minus chance (mean of {len(perm)}) {fmt(summ(pm - c))}  max family mean '
                      f'{max(np.nanmean(P[lam][x]) for x in perm):.3f}')
        lam0 = 0.0
        for lam in [l for l in lams if l > 0]:
            rl = (P[lam0]['lin'] - P[lam]['lin']) / (P[lam0]['lin'] - c)
            r3 = (best3[lam0] - best3[lam]) / (best3[lam0] - c)
            line = f'  rho at lambda={lam:g} (%): linear {fmt(summ(rl), 100, 1)} | best of three {fmt(summ(r3), 100, 1)}'
            print(line)
            if have6:
                r6 = (best6[lam0] - best6[lam]) / (best6[lam0] - c)
                print(f'                         best of six {fmt(summ(r6), 100, 1)} | linear minus best of three '
                      f'{fmt(summ(rl - r3), 100, 1)}')
            rows.append((cname, fname, lam, summ(rl), summ(r3), summ(r6) if have6 else None))

print('\n' + '=' * 110)
print('B. Held-back recordings (whole subject x activity groups) against the default segment split (lambda 0 and 1)')
for cname, tag, factors in CONDS:
    g = load('gait_experiment_output_v3_grpsplit_' + tag)
    s = load('gait_experiment_output_v3_xprobe_' + tag)
    if g is None:
        print(f'{cname}: no results yet')
        continue
    for fname, (stem, dstem, c) in factors.items():
        print(f'\n{cname}, {fname} (chance {c:.3f})')
        for lam in (0.0, 1.0):
            for label, r in (('held-back recordings', g), ('held-back segments ', s)):
                if r is None or f'lambda={lam:g}' not in r:
                    continue
                P = per_seed(r, lam, stem)
                b3 = np.nanmax(np.stack([P[k] for k, _ in THREE]), 0)
                d = np.array(r[f'lambda={lam:g}'].get(f'{dstem}_heldout_tc_seen_seen_raw', [np.nan]), float)
                print(f'  lambda={lam:g} {label}: best of three {fmt(summ(b3))} | disc {fmt(summ(d))} | G {fmt(summ(b3 - d))}')
