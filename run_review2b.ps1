# Second review, point 2.4: the seen/seen reference cell held back as whole subject x activity groups (--split_group
# subject_activity), so no recording of a held-back group (any device, position or session) is in training. Under the
# default segment split, other recordings of the same subject doing the same activity (other phones, other body positions,
# the same session) are in training. Four main conditions, five seeds, lambda = 0 and 1, held-out discriminator.
Set-Location $PSScriptRoot
$hhar = "gait_experiment_output_v2\windows_hz50_win2.56_ov0.5_bike-stairsdown-stairsup-walk_ex-s3mini_2.npz"
$rw   = "har_cache\realworld_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz"
$mobB = "har_cache\mobiact_hz50_w2.56_ov0.5_gap1_min4_acts-stairsdown-stairsup-walk.npz"
$msA  = "har_cache\motionsense_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz"
$g    = @('--epochs','25','--pooling','stats','--mode','adversarial','--nonlinear_probe','--knn_probe','--test_cell_probe',
          '--disc_heldout','--split_group','subject_activity','--probe_fit_cap','10000','--experiment','sweep','--disc_lr_mult','5',
          '--seeds','0','1','2','3','4','--lambda_sweep','0','1')

function Step($dir, $argsList) {
    if (Get-ChildItem "$dir\*.pkl" -ErrorAction SilentlyContinue) {
        "[{0:HH:mm:ss}] skip  {1}" -f (Get-Date), $dir | Out-File review2_progress.txt -Append -Encoding utf8; return
    }
    $t0 = Get-Date
    "[{0:HH:mm:ss}] start {1}" -f $t0, $dir | Out-File review2_progress.txt -Append -Encoding utf8
    & python -W ignore gait_dual_adversarial_v2.py @argsList '--out_dir' "./$dir" *> "$dir.log"
    "[{0:HH:mm:ss}] done  {1}  ({2:N0} min, exit {3})" -f (Get-Date), $dir, ((Get-Date) - $t0).TotalMinutes, $LASTEXITCODE | Out-File review2_progress.txt -Append -Encoding utf8
}
Step 'gait_experiment_output_v3_grpsplit_mobiact_B'       (@('--npz',$mobB,'--held_out_activity','walk') + $g)
Step 'gait_experiment_output_v3_grpsplit_motionsense_amb' (@('--npz',$msA,'--held_out_activity','walk') + $g)
Step 'gait_experiment_output_v3_grpsplit_hhar'            (@('--npz',$hhar,'--held_out_device','s3mini','--held_out_activity','walk') + $g)
Step 'gait_experiment_output_v3_grpsplit_realworld_full'  (@('--npz',$rw,'--held_out_device','waist','--held_out_activity','walk') + $g)
"[{0:HH:mm:ss}] REVIEW2B DONE" -f (Get-Date) | Out-File review2_progress.txt -Append -Encoding utf8
