"""Kaggle driver for one bundle of the MobiAct factorial test (encoder speed x discriminator updates x restarts).

In a Kaggle notebook (GPU), with this bundle added as an input dataset, run one cell:
    import glob; p = glob.glob('/kaggle/input/**/run_factorial_bundle.py', recursive=True); print(p)
    !python {p[0]}
Writes /kaggle/working/out/gait_experiment_output_v3_factorial_mobiact_<cell>/ per cell, progress.txt, one log per cell and
factorial_results_<bundle>.zip at the end (pickles and CSV only).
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
CODE = os.path.join(WORK, 'code')
OUT = os.path.join(WORK, 'out')
os.makedirs(CODE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
shutil.copy(os.path.join(HERE, 'gait_dual_adversarial_v2.py'), CODE)
cfg = json.load(open(os.path.join(HERE, 'jobs.json')))
prog = os.path.join(WORK, 'progress.txt')


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    open(prog, 'a').write(line + '\n')


common = ['--npz', os.path.join(HERE, cfg['npz'])] + cfg['common']
log(f"bundle {cfg['bundle']}: {len(cfg['cells'])} cell(s)")
for c in cfg['cells']:
    name = 'gait_experiment_output_v3_factorial_mobiact_' + c['name']
    extra = ['--lambda_sweep', str(c['lam']), '--backbone_lr_mult', str(c['lr']), '--disc_inner_steps', str(c['k'])]
    if c['r'] > 0:
        extra += ['--disc_restart_every', str(c['r'])]
    args = [sys.executable, '-u', '-W', 'ignore', os.path.join(CODE, 'gait_dual_adversarial_v2.py')] + common + extra + \
           ['--out_dir', os.path.join(OUT, name)]
    log(f"start {c['name']}")
    t0 = time.time()
    with open(os.path.join(WORK, f"factorial_{c['name']}.log"), 'w') as fh:
        rc = subprocess.call(args, stdout=fh, stderr=subprocess.STDOUT, cwd=CODE)
    log(f"done  {c['name']} exit {rc} in {(time.time() - t0) / 60:.0f} min")
with zipfile.ZipFile(os.path.join(WORK, f"factorial_results_{cfg['bundle']}.zip"), 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT):
        for f in files:
            if f.endswith(('.pkl', '.csv')):
                p = os.path.join(root, f)
                z.write(p, os.path.relpath(p, OUT))
    for f in os.listdir(WORK):
        if f.endswith(('.log', '.txt')):
            z.write(os.path.join(WORK, f), f)
log('BUNDLE DONE')
