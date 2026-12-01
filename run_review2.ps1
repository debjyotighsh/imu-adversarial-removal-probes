# Second review: (1) five seeds for every condition behind the selected probe-accuracy reductions (the paper's headline
# numbers): seeds 3 and 4 for the conditions that had three; merged afterwards with merge_select_seeds.py.
# (2) probe adequacy: two further nonlinear probe families (RBF-SVM, gradient-boosted trees) and a larger tuned MLP, plus
# permuted-label controls for every probe (--extra_probes), on the four main conditions, five seeds, at lambda = 0, the
# region where the reduction peaks, and lambda = 1. Held-out discriminator scored on the same cell (--disc_heldout).
# Progress in review2_progress.txt; each step is skipped if its results exist, so the script can be re-run after a stop.
Set-Location $PSScriptRoot
$hhar = "gait_experiment_output_v2\windows_hz50_win2.56_ov0.5_bike-stairsdown-stairsup-walk_ex-s3mini_2.npz"
$rw   = "har_cache\realworld_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz"
$mobB = "har_cache\mobiact_hz50_w2.56_ov0.5_gap1_min4_acts-stairsdown-stairsup-walk.npz"
$mobA = "har_cache\mobiact_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stand-walk.npz"
$msA  = "har_cache\motionsense_hz50_w2.56_ov0.5_gap1_min4_acts-jog-stairsdown-stairsup-walk.npz"
$msL  = "har_cache\motionsense_hz50_w2.56_ov0.5_gap1_min4_acts-all.npz"
$rwl  = @('0','0.05','0.1','0.15','0.2','0.3','1','2')
$sel  = @('--epochs','25','--pooling','stats','--mode','adversarial','--nonlinear_probe','--knn_probe','--test_cell_probe',
          '--split_probe','--probe_fit_cap','10000','--experiment','sweep','--disc_lr_mult','5')
$xp   = @('--epochs','25','--pooling','stats','--mode','adversarial','--nonlinear_probe','--knn_probe','--test_cell_probe',
          '--extra_probes','--disc_heldout','--probe_fit_cap','10000','--experiment','sweep','--disc_lr_mult','5',
          '--seeds','0','1','2','3','4')

function Step($dir, $argsList) {
    if (Get-ChildItem "$dir\*.pkl" -ErrorAction SilentlyContinue) {
        "[{0:HH:mm:ss}] skip  {1}" -f (Get-Date), $dir | Out-File review2_progress.txt -Append -Encoding utf8; return
    }
    $t0 = Get-Date
    "[{0:HH:mm:ss}] start {1}" -f $t0, $dir | Out-File review2_progress.txt -Append -Encoding utf8
    & python -W ignore gait_dual_adversarial_v2.py @argsList '--out_dir' "./$dir" *> "$dir.log"
    "[{0:HH:mm:ss}] done  {1}  ({2:N0} min, exit {3})" -f (Get-Date), $dir, ((Get-Date) - $t0).TotalMinutes, $LASTEXITCODE | Out-File review2_progress.txt -Append -Encoding utf8
}

# (1) seeds 3 and 4 for the three-seed selection conditions (same arguments as run_selection.ps1)
Step 'gait_experiment_output_v3_select_mobiact_B_s34'       (@('--npz',$mobB,'--held_out_activity','walk','--lambda_sweep','0','0.05','0.1','0.25','0.5','1','2','--seeds','3','4') + $sel)
Step 'gait_experiment_output_v3_select_mobiact_A_s34'       (@('--npz',$mobA,'--held_out_activity','walk','--max_train_windows','3579','--lambda_sweep','0','0.05','0.1','0.25','0.5','1','2','--seeds','3','4') + $sel)
Step 'gait_experiment_output_v3_select_motionsense_amb_s34' (@('--npz',$msA,'--held_out_activity','walk','--lambda_sweep','0','0.05','0.1','0.15','0.2','0.3','0.5','1','--seeds','3','4') + $sel)
Step 'gait_experiment_output_v3_select_motionsense_all_s34' (@('--npz',$msL,'--held_out_activity','walk','--max_train_windows','5234','--lambda_sweep','0','0.05','0.1','0.15','0.2','0.3','0.5','1','--seeds','3','4') + $sel)
Step 'gait_experiment_output_v3_select_realworld_cap_s34'   (@('--npz',$rw,'--held_out_device','waist','--held_out_activity','walk','--max_train_windows','15315','--lambda_sweep') + $rwl + @('--seeds','3','4') + $sel)

# (2) probe adequacy and selectivity, five seeds
Step 'gait_experiment_output_v3_xprobe_mobiact_B'       (@('--npz',$mobB,'--held_out_activity','walk','--lambda_sweep','0','0.1','1') + $xp)
Step 'gait_experiment_output_v3_xprobe_motionsense_amb' (@('--npz',$msA,'--held_out_activity','walk','--lambda_sweep','0','0.1','1') + $xp)
Step 'gait_experiment_output_v3_xprobe_hhar'            (@('--npz',$hhar,'--held_out_device','s3mini','--held_out_activity','walk','--lambda_sweep','0','0.15','1') + $xp)
Step 'gait_experiment_output_v3_xprobe_realworld_full'  (@('--npz',$rw,'--held_out_device','waist','--held_out_activity','walk','--lambda_sweep','0','0.15','1') + $xp)
"[{0:HH:mm:ss}] REVIEW2 DONE" -f (Get-Date) | Out-File review2_progress.txt -Append -Encoding utf8
