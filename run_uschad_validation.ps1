# External validation of the checklist on a dataset not used anywhere else in the paper (review 3): USC-HAD.
# The rule (protocol_rule.py, unchanged) and the predictions were frozen first (protocol_frozen_uschad.txt).
# Two conditions, new seeds (20-24), the flags of run_protocol_validation.ps1 plus the matched discriminator and the
# further probe families:
#   U1  USC-HAD ambulatory (walk, stairs up, stairs down, jog), walk held out    three training classes
#   U2  USC-HAD all twelve activities, walk held out                              eleven training classes
# Every USC-HAD trial is a separate recording and forms one segment, so held-back segments are held-back trials.
# Progress in uschad_progress.txt.   Run:  .\run_uschad_validation.ps1
Set-Location $PSScriptRoot
$amb  = "har_cache\uschad_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz"
$all  = "har_cache\uschad_hz50_w2.56_ov0.5_gap1_min4_acts-all.npz"
$lams = @('0','0.05','0.1','0.25','0.5','1')
$base = @('--seeds','20','21','22','23','24','--epochs','25','--pooling','stats','--mode','adversarial','--nonlinear_probe','--knn_probe',
          '--test_cell_probe','--disc_heldout','--matched_probe','--extra_probes','--split_probe','--probe_fit_cap','10000',
          '--experiment','sweep','--disc_lr_mult','5','--lambda_sweep') + $lams
function Cell($name, $extra) {
    if (Get-ChildItem "gait_experiment_output_v3_validate_$name\*.pkl" -ErrorAction SilentlyContinue) { return }
    $t0 = Get-Date
    "[{0:HH:mm:ss}] start {1}" -f $t0, $name | Out-File uschad_progress.txt -Append -Encoding utf8
    & python -W ignore gait_dual_adversarial_v2.py @extra @base '--out_dir' "./gait_experiment_output_v3_validate_$name" *> "validate_$name.log"
    "[{0:HH:mm:ss}] done  {1}  ({2:N0} min, exit {3})" -f (Get-Date), $name, ((Get-Date) - $t0).TotalMinutes, $LASTEXITCODE | Out-File uschad_progress.txt -Append -Encoding utf8
}
Cell 'uschad_amb' @('--npz',$amb,'--held_out_activity','walk')
Cell 'uschad_all' @('--npz',$all,'--held_out_activity','walk')
"[{0:HH:mm:ss}] USCHAD DONE" -f (Get-Date) | Out-File uschad_progress.txt -Append -Encoding utf8
