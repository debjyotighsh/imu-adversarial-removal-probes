# Stage A of the review-5 plan (protocol_frozen_mechanism.txt): why the jointly trained discriminator under-reads.
# Conditions C1-C4, seeds 20-24, 25 epochs, --mechanism_test with snapshots in epochs 1-12. Run from this folder:
#   .\run_mechanism.ps1            (all four conditions; a finished condition is skipped)
# then:  python mechanism_report.py
Set-Location $PSScriptRoot
$hhar = "gait_experiment_output_v2\windows_hz50_win2.56_ov0.5_bike-stairsdown-stairsup-walk_ex-s3mini_2.npz"
$mobi = "har_cache\mobiact_hz50_w2.56_ov0.5_gap1_min4_acts-stairsdown-stairsup-walk.npz"
$common = @('--held_out_activity','walk','--seeds','20','21','22','23','24','--epochs','25','--pooling','stats',
            '--mode','adversarial','--test_cell_probe','--disc_heldout','--probe_fit_cap','10000',
            '--track_dynamics','--mechanism_test','--snap_epochs','12','--experiment','sweep')
function Cond($name, $extra) {
    $out = "gait_experiment_output_v4_mechanism_$name"
    if (Get-ChildItem "$out\*_dynamics.pkl" -ErrorAction SilentlyContinue) { return }
    $t0 = Get-Date
    "[{0:HH:mm:ss}] start {1}" -f $t0, $name | Out-File mechanism_progress.txt -Append -Encoding utf8
    & python gait_dual_adversarial_v2.py @extra @common '--out_dir' "./$out" *> "mechanism_$name.log"
    "[{0:HH:mm:ss}] done  {1}  ({2:N0} min)" -f (Get-Date), $name, ((Get-Date) - $t0).TotalMinutes |
        Out-File mechanism_progress.txt -Append -Encoding utf8
}
Cond 'hhar_dlm5' @('--npz',$hhar,'--held_out_device','s3mini','--disc_lr_mult','5','--lambda_sweep','0.1','1')   # C1, C2
Cond 'hhar_dlm1' @('--npz',$hhar,'--held_out_device','s3mini','--disc_lr_mult','1','--lambda_sweep','1')         # C3
Cond 'mobiact'   @('--npz',$mobi,'--disc_lr_mult','5','--lambda_sweep','1')                                      # C4
"[{0:HH:mm:ss}] MECHANISM DONE" -f (Get-Date) | Out-File mechanism_progress.txt -Append -Encoding utf8
