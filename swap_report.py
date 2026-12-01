"""Activity-target / subject-nuisance runs on four datasets (kaggle_swap bundles; predictions frozen in
protocol_frozen_swap.txt). Unzip each swap_results_bundle_*.zip into kaggle_swap/results/ first.

Per condition and lambda (seed means): activity accuracy in-distribution and on held-out subjects (segment level), the
discriminator's raw training accuracy, the held-out discriminator, the matched discriminator (fresh, warm), the linear /
MLP / k-NN subject probes and their best (balanced accuracy, held-back segments), then Q1-Q5 evaluated as frozen.
    python swap_report.py
"""
import glob
import os
import pickle

import numpy as np
from scipy import stats

R = os.environ.get('SWAP_RESULTS', os.path.join('kaggle_swap', 'results'))
CONDS = [('S1 HHAR', 'hhar_all'), ('S2 RealWorld', 'realworld_all'), ('S3 MobiAct', 'mobiact_sustained'),
         ('S4 MotionSense', 'motionsense_all')]


def raw(v, k):
    x = v.get(k + '_raw')
    return np.array(x, float) if x is not None else np.full(5, np.nan)


def m(v, k):
    x = v.get(k)
    return float(x[0]) if isinstance(x, (tuple, list)) else (float(x) if x is not None else np.nan)


def tci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    mu, s = x.mean(), x.std(ddof=1)
    h = stats.t.ppf(0.975, len(x) - 1) * s / np.sqrt(len(x))
    return mu, mu - h, mu + h


hits = {f'Q{i}': [] for i in range(1, 6)}
for name, tag in CONDS:
    f = glob.glob(os.path.join(R, '**', f'results_swap_{tag}.pkl'), recursive=True)
    if not f:
        print(f'{name}: no results yet')
        continue
    r = pickle.load(open(f[0], 'rb'))
    meta = r.pop('_meta', {})
    ks = sorted(r, key=lambda k: float(k.split('=')[1]))
    c = 1 / meta.get('n_train_subjects', np.nan)
    maj = meta.get('majority_subject_rate', np.nan)
    print(f"\n=== {name} ({meta.get('activities')}, {meta.get('n_train_subjects')} training subjects, chance {c:.3f}, "
          f"majority {maj:.3f}, {meta.get('train_windows')} training windows)")
    print(f"{'lambda':>7}{'act in':>8}{'act new':>8}{'disc raw':>9}{'disc ho':>8}{'match f':>8}{'match w':>8}"
          f"{'lin':>7}{'mlp':>7}{'knn':>7}{'best3':>7}{'G':>7}")
    B3 = {}
    for k in ks:
        v = r[k]
        b3 = np.nanmax(np.stack([raw(v, f'probe_activity{s}_tc_seen_seen') for s in ('', '_mlp', '_knn')]), 0)
        B3[k] = b3
        dho = raw(v, 'disc_act_heldout_tc_seen_seen')
        print(f"{k.split('=')[1]:>7}{v['cells']['seen_seen']['bout_acc'][0]:8.3f}{v['cells']['unseen_subj']['bout_acc'][0]:8.3f}"
              f"{m(v, 'disc_act_acc'):9.3f}{np.nanmean(dho):8.3f}{m(v, 'disc_act_matched_fresh_tc_seen_seen'):8.3f}"
              f"{m(v, 'disc_act_matched_warm_tc_seen_seen'):8.3f}{m(v, 'probe_activity_tc_seen_seen'):7.3f}"
              f"{m(v, 'probe_activity_mlp_tc_seen_seen'):7.3f}{m(v, 'probe_activity_knn_tc_seen_seen'):7.3f}"
              f"{np.nanmean(b3):7.3f}{np.nanmean(b3 - dho):7.3f}")
    k0 = ks[0]
    k1 = min(ks, key=lambda k: abs(float(k.split('=')[1]) - 1))
    v1 = r[k1]
    G = tci(B3[k1] - raw(v1, 'disc_act_heldout_tc_seen_seen'))
    p0 = np.nanmean(B3[k0])
    rho = 100 * (p0 - np.nanmean(B3[k1])) / (p0 - c)
    dmatch = np.nanmean(B3[k1] - raw(v1, 'disc_act_matched_fresh_tc_seen_seen'))
    dnew = r[k1]['cells']['unseen_subj']['bout_acc'][0] - r[k0]['cells']['unseen_subj']['bout_acc'][0]
    draw = m(v1, 'disc_act_acc')
    q = dict(Q1=G[0] > 0.25 and G[1] > 0, Q2=rho < 10, Q3=abs(dmatch) <= 0.05, Q4=dnew <= 0.02, Q5=abs(draw - maj) <= 0.05)
    for kq, ok in q.items():
        hits[kq].append(ok)
    print(f"  lambda=1: G {G[0]:.3f} [{G[1]:.3f}, {G[2]:.3f}]  rho_best {rho:.1f}%  best3-matched {dmatch:+.3f}  "
          f"new-subject activity change {dnew:+.3f}  disc raw {draw:.3f} vs majority {maj:.3f}")
    print('  ' + '  '.join(f"{kq} {'HELD' if ok else 'FAILED'}" for kq, ok in q.items()))

if any(hits.values()):
    print('\nOverall (frozen form):')
    for kq in ('Q1', 'Q2', 'Q3', 'Q4'):
        print(f"  {kq}: {sum(hits[kq])}/{len(hits[kq])} conditions {'-> HELD' if all(hits[kq]) and len(hits[kq]) == 4 else ''}")
    print(f"  Q5: {sum(hits['Q5'])}/{len(hits['Q5'])} conditions (needs >= 3 of 4) "
          f"{'-> HELD' if sum(hits['Q5']) >= 3 else ''}")
