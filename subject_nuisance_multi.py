"""Activity as the TARGET, subject identity as the adversarial NUISANCE, on any windowed dataset.

Generalises subject_nuisance_experiment.py (MotionSense only) to HHAR, RealWorld, MobiAct and MotionSense, with the
same split (about 5/24 of the subjects held out entirely; 15 % of the remaining segments held back as the in-distribution
probe cell), the same model and training, and the checks used elsewhere in the paper: the held-out discriminator, the
matched discriminator (fresh and warm-started), the linear / MLP / k-NN probes and the three further probe families.
The subject probe and discriminator are stored under the 'activity' keys (probe_activity*, disc_act*), because the subject
nuisance sits in the model's activity-head slot; the activity task sits in the identity-head slot (cells[*]['bout_acc']).

    python subject_nuisance_multi.py --npz har_cache/hhar_all.npz --tag hhar_all --seeds 0 1 2 3 4
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch

from gait_dual_adversarial_v2 import _atomic_dump, aggregate, evaluate_everything, train_model
from subject_nuisance_experiment import build_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--activities', nargs='+', default=None, help='keep only these activities (task classes)')
    ap.add_argument('--max_train_windows', type=int, default=0, help='random cap on encoder training windows (0 = none)')
    ap.add_argument('--lambda_sweep', type=float, nargs='+', default=[0, 0.02, 0.05, 0.1, 0.5, 1, 2])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--disc_lr_mult', type=float, default=5.0)
    ap.add_argument('--pooling', type=str, default='stats')
    ap.add_argument('--encoder', type=str, default='cnn')
    ap.add_argument('--disc_hidden', type=int, default=128)
    ap.add_argument('--probe_fit_cap', type=int, default=10000)
    ap.add_argument('--out_dir', type=str, default='.')
    ap.add_argument('--no_extra', action='store_true', help='skip the three further probe families')
    args = ap.parse_args()
    args.nonlinear_probe = True
    args.knn_probe = True
    args.test_cell_probe = True
    args.disc_heldout = True
    args.matched_probe = True
    args.extra_probes = not args.no_extra
    args.mode = 'adversarial'
    args.adv_method = 'grl'
    args.optimizer = 'adam'
    args.constant_lr = False

    os.makedirs(args.out_dir, exist_ok=True)
    dev_torch = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', dev_torch, flush=True)

    d = np.load(args.npz, allow_pickle=True)
    y_subject, y_activity, seg_id = d['y_subject'], d['y_activity'], d['seg_id']
    keep = np.ones(len(y_activity), bool) if not args.activities else np.isin(y_activity, args.activities)
    X = d['X'][keep] if not keep.all() else d['X']
    y_subject, y_activity, seg_id = y_subject[keep], y_activity[keep], seg_id[keep]

    (y_subj_nuisance, y_act_task, train_idx, cells, n_act_train, n_subj_task,
     subj_enc, act_enc, held_subj, train_subj) = build_split(y_subject, y_activity, seg_id)
    if args.max_train_windows and len(train_idx) > args.max_train_windows:
        rng = np.random.RandomState(12345)
        train_idx = np.sort(rng.choice(train_idx, args.max_train_windows, replace=False))
    print(f"[{args.tag}] X={X.shape} train windows={len(train_idx):,} activities={list(act_enc.classes_)} "
          f"training subjects={len(train_subj)} held-out subjects={len(held_subj)} subject chance={1 / n_act_train:.4f}",
          flush=True)
    for name, idx in cells.items():
        print(f"  cell '{name}': {len(idx):,} windows, {len(np.unique(seg_id[idx])) if len(idx) else 0} segments", flush=True)
    meta = dict(tag=args.tag, npz=os.path.basename(args.npz), activities=list(act_enc.classes_),
                n_train_subjects=int(n_act_train), held_out_subjects=[str(subj_enc.classes_[i]) for i in sorted(held_subj)],
                train_windows=int(len(train_idx)), cells={k: int(len(v)) for k, v in cells.items()},
                majority_subject_rate=float(np.bincount(y_subj_nuisance[train_idx]).max() / len(train_idx)),
                args=vars(args))

    ckpt = os.path.join(args.out_dir, f'results_swap_{args.tag}.pkl')
    results = pickle.load(open(ckpt, 'rb')) if os.path.exists(ckpt) else {}
    results['_meta'] = meta
    for lam in args.lambda_sweep:
        key = f'lambda={lam:g}'
        if key in results:
            print(f'Skipping {key} (checkpointed).', flush=True)
            continue
        t0 = time.time()
        runs = []
        for seed in args.seeds:
            model, mean, std, diag = train_model(
                X, y_act_task, y_subj_nuisance, y_subj_nuisance,
                train_idx, n_subj_task, n_act_train, n_act_train,
                use_act=True, use_dev=False, args=args, seed=seed,
                lam_max=lam, mode=args.mode, dev_torch=dev_torch, seg_id=seg_id)
            r = evaluate_everything(model, mean, std, X, y_act_task, y_subj_nuisance, y_subj_nuisance,
                                    seg_id, train_idx, cells, args, dev_torch, seed=seed)
            r.update(diag)
            runs.append(r)
            print(f"  [{args.tag}] {key} seed {seed}: activity in-dist={r['cells']['seen_seen']['bout_acc']:.3f} "
                  f"unseen subj={r['cells']['unseen_subj']['bout_acc']:.3f}  subject probe held-out="
                  f"{r.get('probe_activity_tc_seen_seen', float('nan')):.3f}  disc train={diag['disc_act_acc']:.3f} "
                  f"disc held-out={r.get('disc_act_heldout_tc_seen_seen', float('nan')):.3f} "
                  f"matched={r.get('disc_act_matched_fresh_tc_seen_seen', float('nan')):.3f}", flush=True)
        results[key] = aggregate(runs)
        _atomic_dump(results, ckpt)
        print(f'[{args.tag}] {key} done in {(time.time() - t0) / 60:.1f} min', flush=True)
    print(f'Saved to {ckpt}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
