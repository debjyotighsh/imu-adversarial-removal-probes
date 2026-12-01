"""
Third review: seed-level summaries of run_review3.ps1.

  A. Matched discriminator (gait_experiment_output_v3_matched_*): the trained discriminator head, the same architecture
     retrained on the frozen encoder with the discriminator's own optimisation (fresh and warm-started), and the
     best-of-three probe, all scored with balanced accuracy on the same held-back segments; per-seed differences summarised
     by mean and 95 % t interval over five seeds.
  B. Subject-disjoint folds (gait_experiment_output_v3_sfold_<name>_f<k>): every subject is held out once; three encoder seeds
     per fold. The gap G = best-of-three probe - held-out discriminator and the matched gap on the unseen-subject cell are
     averaged over seeds within a fold, then summarised over folds (mean, 95 % t interval over folds, between-fold SD) and the
     within-fold seed SD is reported beside it. Held-out subjects are disjoint across folds; training pools overlap.

    python review3_stats.py
"""
import glob
import pickle

import numpy as np
from scipy import stats

FACT = {  # factor: (probe stem, discriminator stem, chance by dataset)
    'activity': ('probe_activity', 'disc_act'),
    'device': ('probe_device', 'disc_dev'),
}
CONDS = [('HHAR', 'hhar', {'activity': 1 / 3, 'device': 1 / 2}),
         ('RealWorld (full pool)', 'realworld_full', {'activity': 1 / 3, 'device': 1 / 6}),
         ('MobiAct B (stairs)', 'mobiact_B', {'activity': 1 / 2}),
         ('MotionSense (ambulatory)', 'motionsense_amb', {'activity': 1 / 3})]
NFOLD = {'hhar': 3, 'realworld_full': 5, 'mobiact_B': 5, 'motionsense_amb': 5}


def load(d):
    f = [p for p in glob.glob(d + '/*.pkl') if 'segdetail' not in p and 'dynamics' not in p]
    return pickle.load(open(f[0], 'rb')) if f else None


def ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return f'{x.mean() if n else np.nan:.3f} (n={n})'
    m, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * s / np.sqrt(n)
    return f'{m:.3f} [{m - h:.3f}, {m + h:.3f}] SD {s:.3f} n={n}'


def arr(v, k):
    return np.array(v.get(k + '_raw', [np.nan]), float)


def best3(v, stem, cell):
    return np.nanmax(np.stack([arr(v, f'{stem}{fs}_tc_{cell}') for fs in ('', '_mlp', '_knn')]), 0)


print('=' * 100)
print('A. Matched discriminator on held-back segments (five seeds)')
for cname, tag, facs in CONDS:
    r = load('gait_experiment_output_v3_matched_' + tag)
    if r is None:
        print(f'\n{cname}: no results yet')
        continue
    for fac, c in facs.items():
        stem, dst = FACT[fac]
        print(f'\n{cname}, {"position" if tag.startswith("realworld") and fac == "device" else fac} (chance {c:.3f})')
        for lam in sorted(r, key=lambda k: float(k.split('=')[1])):
            v = r[lam]
            b3 = best3(v, stem, 'seen_seen')
            d = arr(v, f'{dst}_heldout_tc_seen_seen')
            mf = arr(v, f'{dst}_matched_fresh_tc_seen_seen')
            mw = arr(v, f'{dst}_matched_warm_tc_seen_seen')
            print(f'  {lam}: disc {ci(d)} | matched fresh {ci(mf)} | matched warm {ci(mw)} | best3 {ci(b3)}')
            print(f'           G = best3 - disc {ci(b3 - d)} | best3 - matched fresh {ci(b3 - mf)} | '
                  f'matched fresh - disc {ci(mf - d)} | matched warm - disc {ci(mw - d)}')

print('\n' + '=' * 100)
print('B. Subject-disjoint folds: unseen-subject cell, fold means of seed means')
for cname, tag, facs in CONDS:
    K = NFOLD[tag]
    runs = [load(f'gait_experiment_output_v3_sfold_{tag}_f{k}') for k in range(K)]
    have = [k for k in range(K) if runs[k] is not None]
    if not have:
        print(f'\n{cname}: no results yet')
        continue
    for fac, c in facs.items():
        stem, dst = FACT[fac]
        print(f'\n{cname}, {"position" if tag.startswith("realworld") and fac == "device" else fac} '
              f'(chance {c:.3f}); folds done {len(have)}/{K}')
        for lam in ('lambda=0', 'lambda=1'):
            rows = {'G': [], 'Gm': [], 'probe': [], 'disc': [], 'mf': [], 'Gseen': []}
            within = []
            for k in have:
                v = runs[k][lam]
                b3 = best3(v, stem, 'unseen_subject')
                d = arr(v, f'{dst}_heldout_tc_unseen_subject')
                mf = arr(v, f'{dst}_matched_fresh_tc_unseen_subject')
                g = b3 - d
                rows['G'].append(np.nanmean(g))
                rows['Gm'].append(np.nanmean(b3 - mf))
                rows['probe'].append(np.nanmean(b3))
                rows['disc'].append(np.nanmean(d))
                rows['mf'].append(np.nanmean(mf))
                rows['Gseen'].append(np.nanmean(best3(v, stem, 'seen_seen') - arr(v, f'{dst}_heldout_tc_seen_seen')))
                within.append(np.nanstd(g, ddof=1) if np.sum(~np.isnan(g)) > 1 else np.nan)
            print(f'  {lam}: G unseen subjects over folds {ci(rows["G"])}; per-fold {np.round(rows["G"], 3).tolist()}; '
                  f'mean within-fold seed SD {np.nanmean(within):.3f}')
            print(f'            probe {ci(rows["probe"])} | disc {ci(rows["disc"])} | matched fresh {ci(rows["mf"])} | '
                  f'best3 - matched fresh {ci(rows["Gm"])} | G seen subjects {ci(rows["Gseen"])}')
