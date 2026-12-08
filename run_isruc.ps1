# SleepSTGTN on ISRUC, 10-fold subject-level cross-validation (scripts\train_two_stage.py per fold).
# The defaults are the paper's settings:
#   -Subgroup 1 : splits_isruc\s1\10fold_seed1_jkval (~78 / 10 / 10 subjects per fold, the train / val / test
#                 subjects of the JK-STGCN code), checkpoints chosen by val kappa in both stages, no augmentation
#   -Subgroup 3 : splits_isruc\s3\10fold_seed1 (leave one subject out, 9 / 0 / 1), last epoch of both stages,
#                 stage-1 training augmentation
#   both        : cache C:\cache_isruc_s<g>_b50raw100 (datasets\isruc.py defaults: 100 Hz, amplitude kept),
#                 no class weights, stage-2 feature dropout 0.5, L = 7, seed 1
# Folds with test_report.json are skipped; a fold whose stage 1 finished restarts at stage 2. After each fold
# <root>\kfold_summary.txt is refreshed; after the last one, <root>\predictions_test.npz (scripts\predict_folds.py).
# The output folder name encodes the settings (same names as the runs of the paper), e.g.
#   checkpoints_isruc\s1_10fold_seed1_jkval_balanced_fe2stage_b50raw100_s1nocw_s2nocw_s2fd05_stgraph[_L<n>][_abl_<x>]
#
#   .\run_isruc.ps1 -Subgroup 1
#   .\run_isruc.ps1 -Subgroup 1 -Ablate no_temporal -ReuseStage1 <S1 main root>     # stage 2 only
# Long runs: start detached so that they survive closing the editor, e.g.
#   Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine="powershell -NoProfile -ExecutionPolicy Bypass -File $PWD\run_isruc.ps1 -Subgroup 1"; CurrentDirectory="$PWD"}
param(
    [Parameter(Mandatory = $true)][ValidateSet(1, 3)][int]$Subgroup,
    [int[]]$Folds = 1..10,
    [string]$CacheDir = '',                       # default C:\cache_isruc_s<g>_b50raw100
    # stage-1 augmentation: 'paper' = on for S3, off for S1
    [ValidateSet('paper', 'on', 'off')][string]$Augment = 'paper',
    # stage-1 CNN branches (3 = + a 2-s kernel branch) -> suffix _s1sc3
    [ValidateSet(2, 3)][int]$Scales = 2,
    # context length L (odd) -> suffix _L<n>
    [int]$Context = 7,
    # stage-2 ablation / graph variant -> suffix _abl_<name>; several at once '+'-separated,
    # e.g. 'no_spatial+no_global+no_elec' (= "w/o spatial" in the paper)
    [ValidatePattern('^((no_spatial|no_temporal|no_elec|no_global|full_mask|dynrand_mask|dynrand4_mask)(\+(no_spatial|no_temporal|no_elec|no_global|full_mask|dynrand_mask|dynrand4_mask))*)?$')][string]$Ablate = '',
    # copy each fold's stage-1 encoder from this root instead of training it again
    [string]$ReuseStage1 = '',
    [int]$Seed = 1
)
Set-Location $PSScriptRoot
if (-not $CacheDir) { $CacheDir = "C:\cache_isruc_s${Subgroup}_b50raw100" }
if ($Subgroup -eq 1) {
    $SplitDir = '.\splits_isruc\s1\10fold_seed1_jkval'
    $Root     = '.\checkpoints_isruc\s1_10fold_seed1_jkval_balanced_fe2stage'
} else {
    $SplitDir = '.\splits_isruc\s3\10fold_seed1'
    $Root     = '.\checkpoints_isruc\s3_10fold_seed1_balanced_fe2stage'
}
$Root += '_b50raw100_s1nocw'
$Extra = @('--raw-scale', '--s1-no-class-weights')
if ($Augment -eq 'on' -or ($Augment -eq 'paper' -and $Subgroup -eq 3)) { $Root += '_s1aug'; $Extra += '--s1-augment' }
if ($Scales -ne 2) { $Root += "_s1sc$Scales"; $Extra += @('--s1-scales', "$Scales") }
$Root += '_s2nocw_s2fd05_stgraph'
$Extra += @('--s2-no-class-weights', '--s2-feat-dropout', '0.5')
if ($Context -ne 7) { $Root += "_L$Context"; $Extra += @('--context-size', "$Context") }
if ($Ablate) { $Root += "_abl_$Ablate"; $Extra += @('--s2-ablate') + ($Ablate -split '\+') }
if ($Seed -ne 1) { $Root += "_seed$Seed"; $Extra += @('--seed', "$Seed") }

New-Item -ItemType Directory -Force $Root | Out-Null
$Log = "$Root\kfold_status.log"
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
foreach ($k in $Folds) {
    $Ckpt = "$Root\fold$k"
    if (Test-Path "$Ckpt\test_report.json") { "$(Get-Date -Format s) fold$k already done, skipped" | Add-Content $Log; continue }
    New-Item -ItemType Directory -Force $Ckpt | Out-Null
    if ($ReuseStage1) {
        foreach ($f in 'featurenet_best.pt', 'featurenet_history.json') {
            Copy-Item "$ReuseStage1\fold$k\$f" $Ckpt -ErrorAction Stop
        }
    }
    "$(Get-Date -Format s) fold$k start" | Add-Content $Log
    $p = Start-Process python -NoNewWindow -PassThru -Wait `
        -ArgumentList (@('scripts\train_two_stage.py', '--cache-dir', $CacheDir, '--splits-file', "$SplitDir\fold$k.json",
                         '--ckpt-dir', $Ckpt) + $Extra) `
        -RedirectStandardOutput "$Ckpt\train_stdout.log" -RedirectStandardError "$Ckpt\train_stderr.log"
    $result = if ($p.ExitCode -eq 0) { 'OK' } else { "FAILED (exit $($p.ExitCode))" }
    "$(Get-Date -Format s) fold$k $result" | Add-Content $Log
    python scripts\aggregate_kfold.py --root $Root | Out-File -Encoding utf8 "$Root\kfold_summary.txt"
}
$done = (Get-ChildItem "$Root\fold*\test_report.json" -ErrorAction SilentlyContinue).Count
if ($done -eq 10 -and -not (Test-Path "$Root\predictions_test.npz")) {
    python scripts\predict_folds.py --root $Root *> "$Root\predict_folds.log"
}
"$(Get-Date -Format s) DONE folds $($Folds -join ',') ($done/10 with results)" | Add-Content $Log
