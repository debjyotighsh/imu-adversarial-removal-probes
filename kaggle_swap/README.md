# Activity-target / subject-nuisance runs (Section 5)

Each `bundle_*` folder held the code, `run_bundle.py`, its `jobs.json` and one windowed dataset (`.npz`, built with
`har_datasets.py`; **not redistributed**). To rerun, build the windowed arrays locally, put the `.npz` named in
`jobs.json` next to the three scripts (`gait_dual_adversarial_v2.py`, `subject_nuisance_experiment.py`,
`subject_nuisance_multi.py`) and `run_bundle.py`, and run `python run_bundle.py` (a GPU is recommended; on Kaggle the
three bundles took 131, 180 and 201 min). Predictions and hashes were frozen before the runs in
`../protocol_frozen_swap.txt`. The stored results are in `results.zip` under `kaggle_swap/results/`; score them with
`python swap_report.py`.
