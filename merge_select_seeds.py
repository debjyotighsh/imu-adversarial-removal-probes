"""
Second review: five seeds for every condition behind the selected probe-accuracy reductions.
Merges the seeds-3,4 reruns (gait_experiment_output_v3_select_<name>_s34, from run_review2.ps1) into the original three-seed
selection runs (gait_experiment_output_v3_select_<name>, seeds 0,1,2) for the five conditions that had three seeds.
Same rule as merge_extra_seeds.py: every '*_raw' list is concatenated and every metric with a '_raw' counterpart is recomputed
from the merged five values; the 'cells' sub-dict (no raw values) is pooled with the exact two-group mean/variance identity.
Writes gait_experiment_output_v3_select_<name>_merged5/ and leaves both sources untouched.

    python merge_select_seeds.py
"""
import glob
import os
import pickle

import numpy as np

NAMES = ['mobiact_B', 'mobiact_A', 'motionsense_amb', 'motionsense_all', 'realworld_cap']


def pooled_mean_std(m1, s1, n1, m2, s2, n2):
    n = n1 + n2
    m = (n1 * m1 + n2 * m2) / n
    var = (n1 * (s1 ** 2 + (m1 - m) ** 2) + n2 * (s2 ** 2 + (m2 - m) ** 2)) / n
    return m, float(np.sqrt(max(var, 0.0)))


def merge_lambda_dict(va, vb, na, nb):
    out = {}
    raw_keys = set(k for k in va if k.endswith('_raw')) | set(k for k in vb if k.endswith('_raw'))
    for k in raw_keys:
        ra, rb = va.get(k), vb.get(k)
        out[k] = (list(ra) if ra is not None else []) + (list(rb) if rb is not None else [])
    for k in list(out.keys()):
        base = k[:-len('_raw')]
        if base.endswith('_correct') or base.endswith('_n') or base.endswith('_conf'):
            continue
        try:
            arr = np.array(out[k], dtype=float)
            with np.errstate(invalid='ignore'):
                out[base] = (float(np.nanmean(arr)), float(np.nanstd(arr)))
        except (TypeError, ValueError):
            pass
    if 'cells' in va and 'cells' in vb:
        out['cells'] = {}
        for cell in va['cells']:
            out['cells'][cell] = {}
            for metric in va['cells'][cell]:
                m1, s1 = va['cells'][cell][metric]
                m2, s2 = vb['cells'][cell][metric]
                if np.isnan(m1) and np.isnan(m2):
                    out['cells'][cell][metric] = (float('nan'), float('nan'))
                elif np.isnan(m1) or np.isnan(m2):
                    out['cells'][cell][metric] = (m2, s2) if np.isnan(m1) else (m1, s1)
                else:
                    out['cells'][cell][metric] = pooled_mean_std(m1, s1, na, m2, s2, nb)
    return out


def main_pkl(d):
    hits = [p for p in glob.glob(os.path.join(d, '*.pkl')) if 'segdetail' not in p and 'dynamics' not in p]
    assert len(hits) == 1, (d, hits)
    return hits[0]


for name in NAMES:
    a = main_pkl(f'gait_experiment_output_v3_select_{name}')
    b = main_pkl(f'gait_experiment_output_v3_select_{name}_s34')
    ra, rb = pickle.load(open(a, 'rb')), pickle.load(open(b, 'rb'))
    assert set(ra) == set(rb), (name, set(ra) ^ set(rb))
    na = len(next(v for k, v in ra[next(iter(ra))].items() if k.endswith('_raw') and isinstance(v, list)))
    nb = len(next(v for k, v in rb[next(iter(rb))].items() if k.endswith('_raw') and isinstance(v, list)))
    merged = {k: merge_lambda_dict(ra[k], rb[k], na, nb) for k in ra}
    out_dir = f'gait_experiment_output_v3_select_{name}_merged5'
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.basename(a).replace('seeds0-1-2', 'seeds0-1-2-3-4'))
    pickle.dump(merged, open(out, 'wb'))
    print(f'{name}: {na} + {nb} seeds -> {out}')
