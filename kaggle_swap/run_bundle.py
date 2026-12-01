"""Kaggle driver for one bundle of the activity-target / subject-nuisance runs.

In a Kaggle notebook (GPU T4 or P100, Internet off is fine), with this bundle added as an input dataset, run one cell:
    !python /kaggle/input/<this-dataset>/run_bundle.py
Everything is written to /kaggle/working: one results_swap_<tag>.pkl per job (checkpointed after every lambda), one log
per job, progress.txt, and swap_results_<bundle>.zip at the end. Download the zip from the notebook's Output tab.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.join(HERE, 'working')
os.makedirs(WORK, exist_ok=True)
CODE = os.path.join(WORK, 'code')
os.makedirs(CODE, exist_ok=True)
for f in ('gait_dual_adversarial_v2.py', 'subject_nuisance_experiment.py', 'subject_nuisance_multi.py'):
    shutil.copy(os.path.join(HERE, f), CODE)
cfg = json.load(open(os.path.join(HERE, 'jobs.json')))
prog = os.path.join(WORK, 'progress.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    open(prog, 'a').write(line + '\n')


log(f"bundle {cfg['bundle']}: {len(cfg['jobs'])} job(s)")
for job in cfg['jobs']:
    args = [sys.executable, '-u', '-W', 'ignore', os.path.join(CODE, 'subject_nuisance_multi.py'),
            '--npz', os.path.join(HERE, job['npz']), '--tag', job['tag'], '--out_dir', WORK] + job.get('extra', [])
    log(f"start {job['tag']}: {' '.join(args[4:])}")
    t0 = time.time()
    with open(os.path.join(WORK, f"{job['tag']}.log"), 'w') as fh:
        rc = subprocess.call(args, stdout=fh, stderr=subprocess.STDOUT, cwd=CODE)
    log(f"done  {job['tag']} exit {rc} in {(time.time() - t0) / 60:.0f} min")
with zipfile.ZipFile(os.path.join(WORK, f"swap_results_{cfg['bundle']}.zip"), 'w', zipfile.ZIP_DEFLATED) as z:
    for f in os.listdir(WORK):
        if f.endswith(('.pkl', '.log', '.txt')):
            z.write(os.path.join(WORK, f), f)
log('BUNDLE DONE')
