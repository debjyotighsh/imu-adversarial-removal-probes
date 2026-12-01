# Third review round.
#  (1) Discriminator-probe matching: the discriminator head's own architecture retrained on the frozen encoder with the
#      discriminator's optimiser, rate, schedule, epochs, batch and training pool (--matched_probe), fresh and warm-started,
#      on the four main conditions, five seeds, the same lambdas as the extra-probe runs.
#  (2) Independent subject replication: subject-disjoint folds (every subject held out once; HHAR 3 folds of 3 subjects,
#      the others 5 folds), three encoder seeds per fold, lambda 0 and 1, held-out discriminator and matched probes.
# Progress in review3_progress.txt.   Run:  .\run_review3.ps1
Set-Location $PSScriptRoot
$hhar = "gait_experiment_output_v2\windows_hz50_win2.56_ov0.5_bike-stairsdown-stairsup-walk_ex-s3mini_2.npz"
$rw   = "har_cache\realworld_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz"
$mobB = "har_cache\mobiact_hz50_w2.56_ov0.5_gap1_min4_acts-stairsdown-stairsup-walk.npz"
$msA  = "har_cache\motionsense_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz"
$base = @('--epochs','25','--pooling','stats','--mode','adversarial','--nonlinear_probe','--knn_probe','--test_cell_probe',
          '--disc_heldout','--matched_probe','--probe_fit_cap','10000','--experiment','sweep','--disc_lr_mult','5')

function Step($dir, $argsList) {
    if (Get-ChildItem "$dir\*.pkl" -ErrorAction SilentlyContinue) {
        "[{0:HH:mm:ss}] skip  {1}" -f (Get-Date), $dir | Out-File review3_progress.txt -Append -Encoding utf8; return
    }
    $t0 = Get-Date
    "[{0:HH:mm:ss}] start {1}" -f $t0, $dir | Out-File review3_progress.txt -Append -Encoding utf8
    & python -W ignore gait_dual_adversarial_v2.py @argsList '--out_dir' "./$dir" *> "$dir.log"
    "[{0:HH:mm:ss}] done  {1}  ({2:N0} min, exit {3})" -f (Get-Date), $dir, ((Get-Date) - $t0).TotalMinutes, $LASTEXITCODE | Out-File review3_progress.txt -Append -Encoding utf8
}

$s5 = @('--seeds','0','1','2','3','4')
Step 'gait_experiment_output_v3_matched_mobiact_B'       (@('--npz',$mobB,'--held_out_activity','walk','--lambda_sweep','0','0.1','1') + $base + $s5)
Step 'gait_experiment_output_v3_matched_motionsense_amb' (@('--npz',$msA,'--held_out_activity','walk','--lambda_sweep','0','0.1','1') + $base + $s5)
Step 'gait_experiment_output_v3_matched_hhar'            (@('--npz',$hhar,'--held_out_device','s3mini','--held_out_activity','walk','--lambda_sweep','0','0.15','1') + $base + $s5)
Step 'gait_experiment_output_v3_matched_realworld_full'  (@('--npz',$rw,'--held_out_device','waist','--held_out_activity','walk','--lambda_sweep','0','0.15','1') + $base + $s5)

$s3 = @('--seeds','0','1','2','--lambda_sweep','0','1')
foreach ($k in 0..2) { Step "gait_experiment_output_v3_sfold_hhar_f$k" (@('--npz',$hhar,'--held_out_device','s3mini','--held_out_activity','walk','--hold_subjects_nfolds','3','--hold_subjects_fold',"$k") + $base + $s3) }
foreach ($k in 0..4) { Step "gait_experiment_output_v3_sfold_mobiact_B_f$k" (@('--npz',$mobB,'--held_out_activity','walk','--hold_subjects_nfolds','5','--hold_subjects_fold',"$k") + $base + $s3) }
foreach ($k in 0..4) { Step "gait_experiment_output_v3_sfold_motionsense_amb_f$k" (@('--npz',$msA,'--held_out_activity','walk','--hold_subjects_nfolds','5','--hold_subjects_fold',"$k") + $base + $s3) }
foreach ($k in 0..4) { Step "gait_experiment_output_v3_sfold_realworld_full_f$k" (@('--npz',$rw,'--held_out_device','waist','--held_out_activity','walk','--hold_subjects_nfolds','5','--hold_subjects_fold',"$k") + $base + $s3) }
"[{0:HH:mm:ss}] REVIEW3 DONE" -f (Get-Date) | Out-File review3_progress.txt -Append -Encoding utf8
