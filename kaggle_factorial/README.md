# Factorial test on MobiAct condition B (Appendix, Training Dynamics and the Factorial Test)

Each `factorial_bundle_*` folder held `gait_dual_adversarial_v2.py`, `run_factorial_bundle.py`, its `jobs.json` and the
MobiAct stairs windows (`mobiact_hz50_w2.56_ov0.5_gap1_min4_acts-stairsdown-stairsup-walk.npz`, built with
`har_datasets.py`; **not redistributed**, MobiAct is under a data-usage agreement). To rerun, put that file next to the
two scripts and the `jobs.json` and run `python run_factorial_bundle.py` (GPU recommended; each bundle took about 20 min on
Kaggle). Predictions and hashes were frozen first in `../protocol_frozen_factorial_mobiact.txt`. The stored results are in
`results.zip`; score them with `python factorial_report.py gait_experiment_output_v3_factorial_mobiact_`.
