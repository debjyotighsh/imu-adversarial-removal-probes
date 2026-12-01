"""Selectivity (review 2.3): can a factor be read from the other known variables alone (proxies), without the representation?

For each main condition and factor, a logistic regression is fitted on one-hot codes of the proxy variables (subject, and
the device or body position where the dataset has one) of the training pool and scored, with balanced accuracy, on the same
held-back reference cell the probes use (default segment split, same seed as the paper's runs). If the proxies alone read
the factor at chance, the probes' near-ceiling readings cannot come from those proxies.

    python proxy_baseline.py
"""
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import OneHotEncoder

from gait_dual_adversarial_v2 import build_2d_split

CONDS = [
    ('HHAR (central)', r'gait_experiment_output_v2\windows_hz50_win2.56_ov0.5_bike-stairsdown-stairsup-walk_ex-s3mini_2.npz', 's3mini', 'walk'),
    ('RealWorld (full pool)', r'har_cache\realworld_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz', 'waist', 'walk'),
    ('MobiAct B (stairs)', r'har_cache\mobiact_hz50_w2.56_ov0.5_gap1_min4_acts-stairsdown-stairsup-walk.npz', '__none__', 'walk'),
    ('MotionSense (ambulatory)', r'har_cache\motionsense_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz', '__none__', 'walk'),
]


def fit_score(Xtr, ytr, Xte, yte):
    enc = OneHotEncoder(handle_unknown='ignore').fit(Xtr)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        clf = LogisticRegression(max_iter=3000).fit(enc.transform(Xtr), ytr)
        return float(balanced_accuracy_score(yte, clf.predict(enc.transform(Xte))))


rows = []
for name, path, hd, ha in CONDS:
    z = np.load(path, allow_pickle=True)
    k = set(z.keys())                                   # the HHAR array uses y_* names
    subj = np.asarray(z['subject' if 'subject' in k else 'y_subject']).astype(str)
    act = np.asarray(z['activity' if 'activity' in k else 'y_activity']).astype(str)
    dev = np.asarray(z['nuisance' if 'nuisance' in k else 'y_device']).astype(str)
    tr, cells = build_2d_split(z['seg_id'], act, dev, hd, ha, 0.15)
    te = cells['seen_seen']
    has_nuis = len(np.unique(dev[tr])) > 1
    targets = [('activity', act)] + ([('device' if 'HHAR' in name else 'position', dev)] if has_nuis else [])
    for fname, y in targets:
        chance = 1 / len(np.unique(y[tr]))
        proxies = [('subject', subj)] + ([('device' if 'HHAR' in name else 'position', dev)] if has_nuis and fname == 'activity' else []) \
                  + ([('activity', act)] if fname != 'activity' else [])
        X_tr = np.stack([p[1][tr] for p in proxies], 1)
        X_te = np.stack([p[1][te] for p in proxies], 1)
        acc = fit_score(X_tr, y[tr], X_te, y[te])
        rows.append((name, fname, ' + '.join(p[0] for p in proxies), acc, chance))
        print(f'{name:26s} {fname:9s} from {rows[-1][2]:22s}: balanced accuracy {acc:.3f} (chance {chance:.3f})')
