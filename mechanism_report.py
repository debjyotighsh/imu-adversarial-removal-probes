"""Stage A analysis (protocol_frozen_mechanism.txt): why the jointly trained activity discriminator under-reads.

Reads the 'mechanism' records of the *_dynamics.pkl files written with --mechanism_test, applies the frozen
predictions P1-P4 per seed, and gives the verdict per primary condition (M supported / H supported / not
identified). Writes mechanism_report_seeds.csv, mechanism_report_summary.csv and mechanism_lag.png (mean lag
matrix of each condition). Committed before the runs and run once on their outputs.

    python mechanism_report.py
    python mechanism_report.py --cond NAME=DIR[@lambda] ...   (default: the four conditions of the protocol)
"""
import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

DEFAULT = {"C1 HHAR lambda=1 dlm5": ("gait_experiment_output_v4_mechanism_hhar_dlm5", "lambda=1", True),
           "C2 HHAR lambda=0.1 dlm5": ("gait_experiment_output_v4_mechanism_hhar_dlm5", "lambda=0.1", False),
           "C3 HHAR lambda=1 dlm1": ("gait_experiment_output_v4_mechanism_hhar_dlm1", "lambda=1", False),
           "C4 MobiAct B lambda=1 dlm5": ("gait_experiment_output_v4_mechanism_mobiact", "lambda=1", True)}
MIN_SEEDS = 4


def seed_record(m):
    meta = m["meta"]
    t = np.array([x["epoch"] for x in meta], float)
    tag = np.array([x["tag"] for x in meta])
    lag, probe = np.asarray(m["lag"], float), np.asarray(m["probe"], float)
    n_cls = int(m.get("n_classes_present", 0)) or None      # classes present in the training pool
    chance = 1.0 / n_cls if n_cls else np.nan
    own = np.diag(lag)
    win = np.where((tag == "within") & (t >= 1.0) & (own < chance + 0.10))[0]
    # P1: a head reads the encoder from shortly before it better than its own
    adv = []
    for i in win:
        earlier = np.where((t < t[i]) & (t[i] - t <= 0.5))[0]
        if len(earlier):
            adv.append(np.nanmax(lag[i, earlier]) - own[i])
    p1_val = float(np.mean(adv)) if adv else np.nan
    # P2 / P4: steps for the final head to come within 0.05 of the final probe
    target = probe[-1] - 0.05
    rec = m["recovery_final"]
    spe = int(m["steps_per_epoch_fit"])
    hits = sorted(s for s, v in rec.items() if v >= target)
    steps_to = hits[0] if hits else np.inf
    # P3: drift along the head's directions against the gap, over consecutive pairs
    gap = probe - own
    along = np.array([d["along_head"] for d in m["drift"]], float)
    overall = np.array([d["overall"] for d in m["drift"]], float)
    rho_along = spearmanr(along, gap[1:], nan_policy="omit").correlation
    rho_overall = spearmanr(overall, gap[1:], nan_policy="omit").correlation
    dead = np.array([h["dead_units"] for h in m["health"]], float)
    dead_med = float(np.median(dead[win])) if len(win) else np.nan
    return dict(n_snapshots=len(t), chance=chance, collapse_window=len(win), own_final=own[-1], probe_final=probe[-1],
                gap_final=probe[-1] - own[-1], P1_value=p1_val, P1=bool(np.isfinite(p1_val) and p1_val >= 0.20),
                steps_to_recover=steps_to, steps_per_epoch=spe, P2=bool(steps_to <= min(50, spe / 2)),
                rho_along=rho_along, rho_overall=rho_overall,
                P3=bool(np.isfinite(rho_along) and rho_along >= 0.5 and rho_along > rho_overall),
                dead_units_median=dead_med, P4=bool(np.isfinite(dead_med) and dead_med >= 0.5 and steps_to > spe),
                fresh_steps=min([s for s, v in m["recovery_fresh"].items() if v >= target], default=np.inf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", nargs="*", help="NAME=DIR[@lambda] (primary if NAME starts with *)")
    a = ap.parse_args()
    conds = DEFAULT if not a.cond else {
        c.split("=", 1)[0].lstrip("*"): (c.split("=", 1)[1].split("@")[0],
                                         "lambda=" + (c.split("@")[1] if "@" in c else "1"), c.startswith("*"))
        for c in a.cond}
    rows, summ, lags = [], [], {}
    for name, (d, lam, primary) in conds.items():
        f = glob.glob(os.path.join(d, "*_dynamics.pkl"))
        if not f:
            print("%s: no output in %s" % (name, d))
            continue
        dyn = pickle.load(open(f[0], "rb"))
        runs = dyn.get(lam, [])
        recs = []
        for run in runs:
            if not run.get("mechanism"):
                continue
            r = seed_record(run["mechanism"])
            r.update(condition=name, seed=run["seed"])
            recs.append(r)
            rows.append(r)
        if not recs:
            print("%s: no mechanism records" % name)
            continue
        lags[name] = np.nanmean(np.stack([np.asarray(run["mechanism"]["lag"], float) for run in runs
                                          if run.get("mechanism")]), 0)
        k = {p: sum(r[p] for r in recs) for p in ("P1", "P2", "P3", "P4")}
        n = len(recs)
        held = {p: k[p] >= MIN_SEEDS for p in k}
        if not primary:
            verdict = "descriptive (no verdict)"
        elif held["P4"]:
            verdict = "H supported"
        elif held["P1"] and held["P2"]:
            verdict = "M supported"
        else:
            verdict = "not identified"
        summ.append(dict(condition=name, seeds=n, **{p + "_seeds": k[p] for p in k}, verdict=verdict,
                         gap_final_mean=np.mean([r["gap_final"] for r in recs]),
                         steps_to_recover_median=np.median([r["steps_to_recover"] for r in recs]),
                         P1_value_mean=np.nanmean([r["P1_value"] for r in recs])))
    seeds = pd.DataFrame(rows)
    summary = pd.DataFrame(summ)
    pd.set_option("display.width", 220)
    print(seeds.round(3).to_string(index=False))
    print()
    print(summary.round(3).to_string(index=False))
    seeds.to_csv("mechanism_report_seeds.csv", index=False)
    summary.to_csv("mechanism_report_summary.csv", index=False)
    if lags:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(lags), figsize=(3.2 * len(lags), 3.0), squeeze=False)
        for ax, (name, L) in zip(axes[0], lags.items()):
            im = ax.imshow(L, vmin=0, vmax=1, cmap="Blues", origin="upper")
            ax.set_title(name, fontsize=7)
            ax.set_xlabel("encoder snapshot j")
            ax.set_ylabel("head snapshot i")
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="balanced accuracy")
        fig.savefig("mechanism_lag.png", dpi=200, bbox_inches="tight")
    print("wrote mechanism_report_seeds.csv, mechanism_report_summary.csv, mechanism_lag.png")


if __name__ == "__main__":
    main()
