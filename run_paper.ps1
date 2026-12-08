# Every SleepSTGTN experiment of the paper, one after another (finished folds are skipped, so the script can
# simply be started again). Progress -> checkpoints_isruc\run_paper.log.
#   1. ISRUC caches (datasets\isruc.py defaults), if missing
#   2. main results: ISRUC-S1 and ISRUC-S3 (Table 3)
#   3. ISRUC-S1, stage 2 only (the stage-1 encoder of the S1 main run is reused fold by fold):
#      ablations (Table 4), graph variants (Table 5), context length L (Table 6)
#   4. ISRUC-S1 with the three-branch encoder, both stages (Table 7)
#   5. attention / feature extraction of the two main runs, paper tables and figures (-> .\figures)
# This takes many hours; start detached so that it survives closing the editor:
#   Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine="powershell -NoProfile -ExecutionPolicy Bypass -File $PWD\run_paper.ps1"; CurrentDirectory="$PWD"}
param([string]$DataRoot = 'D:\ISRUC_SLEEP')
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
New-Item -ItemType Directory -Force checkpoints_isruc | Out-Null
$Log = '.\checkpoints_isruc\run_paper.log'
function Note([string]$m) { "$(Get-Date -Format s) $m" | Add-Content $Log }
$S1 = '.\checkpoints_isruc\s1_10fold_seed1_jkval_balanced_fe2stage_b50raw100_s1nocw_s2nocw_s2fd05_stgraph'
$S3 = '.\checkpoints_isruc\s3_10fold_seed1_balanced_fe2stage_b50raw100_s1nocw_s1aug_s2nocw_s2fd05_stgraph'

foreach ($g in 1, 3) {
    $cache = "C:\cache_isruc_s${g}_b50raw100"
    if (-not (Test-Path "$cache\index.npz")) {
        Note "build cache $cache"
        python -m datasets.isruc --data-root $DataRoot --subgroup $g --out-dir $cache *> "$cache.log"
    }
}
Note 'S1 main'; & .\run_isruc.ps1 -Subgroup 1
Note 'S3 main'; & .\run_isruc.ps1 -Subgroup 3
if ((Get-ChildItem "$S1\fold*\featurenet_best.pt").Count -lt 10) { Note 'S1 main run incomplete, abort'; exit 1 }
foreach ($abl in 'no_temporal', 'no_spatial+no_global+no_elec', 'no_global',       # Table 4
                 'full_mask', 'dynrand4_mask', 'dynrand_mask') {                  # Table 5
    Note "S1 $abl"; & .\run_isruc.ps1 -Subgroup 1 -Ablate $abl -ReuseStage1 $S1
}
foreach ($L in 3, 5, 11, 15, 21) {                                                 # Table 6
    Note "S1 L=$L"; & .\run_isruc.ps1 -Subgroup 1 -Context $L -ReuseStage1 $S1
}
Note 'S1 three-branch encoder'; & .\run_isruc.ps1 -Subgroup 1 -Scales 3           # Table 7

Note 'attention'
if (-not (Test-Path "$S1\attention_test.npz")) {
    python scripts\extract_attention.py --root $S1 --out "$S1\attention_test.npz" --feat-fold 7 *> "$S1\extract_attention.log"
}
if (-not (Test-Path "$S3\attention_test.npz")) {
    python scripts\extract_attention.py --root $S3 --out "$S3\attention_test.npz" *> "$S3\extract_attention.log"
}
python scripts\subset_metrics.py *> .\checkpoints_isruc\paper_tables.txt
python scripts\plot_paper_figures.py --out-dir figures *> .\checkpoints_isruc\paper_figures.log
Note 'ALL DONE (tables: checkpoints_isruc\paper_tables.txt, figures: .\figures)'
