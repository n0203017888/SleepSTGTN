# SleepSTGTN

**Spatio-Temporal Graph Transformer Network with Scalp-Topology Graphs for Sleep Staging**

SleepSTGTN classifies 30-s epochs of multichannel EEG into the five AASM sleep stages
(W, N1, N2, N3, REM) from six EEG channels (F3, F4, C3, C4, O1, O2).

- A **multi-scale convolutional encoder** extracts one feature vector per EEG channel of every epoch
  (two branches with 0.5-s and 4-s first kernels).
- A **spatial encoder** applies masked self-attention over a **scalp-topology graph** of the six
  electrodes plus a global node connected to all electrodes.
- A **temporal encoder** applies self-attention to each node across seven consecutive epochs.
- The two encoders alternate for two layers, and a **multi-query cross-attention readout**
  summarizes the nodes of the centre epoch for classification.

The model has 0.51 M parameters and is trained in two stages: first the encoder, then the graph
transformer on the frozen encoder features.

<p align="center">
  <img src="assets/architecture.png" width="900" alt="SleepSTGTN architecture">
</p>

## Results

ISRUC-Sleep, six EEG channels, subject-level cross-validation. Every subject is tested once, and
the metrics are pooled over all test epochs. As in MSTGCN and JK-STGCN, the last 30 epochs of each
recording are excluded from the evaluation.

| Subgroup | Accuracy | Macro-F1 | Cohen's κ | F1 W | F1 N1 | F1 N2 | F1 N3 | F1 REM |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ISRUC-S1 (98 subjects, 10-fold) | 0.811 | 0.787 | 0.755 | 0.899 | 0.542 | 0.805 | 0.882 | 0.806 |
| ISRUC-S3 (10 subjects, leave-one-subject-out) | 0.799 | 0.784 | 0.741 | 0.894 | 0.580 | 0.801 | 0.858 | 0.786 |

Comparison with graph-based baselines. The baselines were re-trained from their released code
with the same six EEG channels and the same test subjects; that code is not part of this
repository.

| Model | ISRUC-S1 Acc | MF1 | κ | ISRUC-S3 Acc | MF1 | κ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| GraphSleepNet | 0.759 | 0.726 | 0.686 | 0.739 | 0.719 | 0.664 |
| MSTGCN | 0.774 | 0.751 | 0.708 | 0.764 | 0.736 | 0.695 |
| JK-STGCN | 0.805 | 0.781 | 0.748 | 0.774 | 0.755 | 0.709 |
| DGraphormer-SleepNet | 0.794 | 0.765 | 0.732 | 0.783 | 0.766 | 0.721 |
| MixSleepNet † | – | – | – | 0.785 | 0.766 | 0.723 |
| **SleepSTGTN** | **0.811** | **0.787** | **0.755** | **0.799** | **0.784** | **0.741** |

† Result reported in its paper, with its own split and preprocessing (code not available).

<p align="center">
  <img src="assets/confusion_matrix.png" width="640" alt="Pooled confusion matrices on ISRUC-S1 and ISRUC-S3">
</p>

The spatial attention per sleep stage on ISRUC-S1 is shown below. Each arrow is one edge of the
scalp-topology graph, and red means more attention than uniform.

<p align="center">
  <img src="assets/attention_s1.png" width="880" alt="Spatial attention over the scalp-topology graph per sleep stage">
</p>

## Repository layout

```
models/sleepstgtn.py         EpochFeatureNet (stage 1), SleepSTGTN (stage 2), scalp-topology graph
datasets/isruc.py            ISRUC-Sleep cache builder (channels, filtering, resampling, labels)
scripts/train_two_stage.py   two-stage training and test of one fold
scripts/aggregate_kfold.py   pooled / per-fold metrics of a k-fold run (all test epochs)
scripts/predict_folds.py     per-epoch test predictions of a k-fold run -> predictions_test.npz
scripts/subset_metrics.py    the paper's tables (last 30 epochs of each recording excluded)
scripts/extract_attention.py spatial / temporal attention and features of the test epochs
scripts/plot_paper_figures.py the paper's figures
splits_isruc/                subject splits (s1/10fold_seed1_jkval, s3/10fold_seed1)
run_isruc.ps1                one configuration, 10 folds (defaults = paper settings)
run_paper.ps1                every experiment of the paper, then tables and figures
```

## Setup

```bash
pip install -r requirements.txt     # install PyTorch with CUDA first, see pytorch.org
```

Training keeps the whole split on the GPU in fp16 (ISRUC-S1: about 3 GB). Tested with Python 3.11,
PyTorch 2.11 and CUDA 12.8 on one NVIDIA RTX 5090.

## Data

Download subgroups I and III of [ISRUC-Sleep](https://sleeptight.isr.uc.pt/) and extract them as
`<root>/Data_of_Subgroup_<g>/Subject_<n>/` (with `<n>.rec` and `<n>_1.txt`). Then build the caches:

```bash
python -m datasets.isruc --data-root <root> --subgroup 1 --out-dir C:/cache_isruc_s1_b50raw100   # ~5.9 GB
python -m datasets.isruc --data-root <root> --subgroup 3 --out-dir C:/cache_isruc_s3_b50raw100   # ~0.6 GB
```

The caches use the following preprocessing:
- channels F3, F4, C3, C4, O1 and O2, each referenced to the contralateral mastoid;
- a 50 Hz notch and a 0.3–50 Hz zero-phase Butterworth bandpass;
- resampling from 200 Hz to 100 Hz;
- amplitude kept in µV (only the channel mean is removed);
- labels of the first expert.

ISRUC-S1 subjects 8 and 40 do not contain all six channels and are skipped.

## Training and evaluation

On Windows (PowerShell), one configuration with the paper settings:

```powershell
.\run_isruc.ps1 -Subgroup 1      # 10 folds -> checkpoints_isruc\s1_..._stgraph\fold<k>\
.\run_isruc.ps1 -Subgroup 3
```

The same training for one fold, on any OS:

```bash
python scripts/train_two_stage.py --cache-dir C:/cache_isruc_s1_b50raw100 \
    --splits-file splits_isruc/s1/10fold_seed1_jkval/fold1.json --ckpt-dir runs/s1/fold1 \
    --raw-scale --s1-no-class-weights --s2-no-class-weights --s2-feat-dropout 0.5
# ISRUC-S3: --splits-file splits_isruc/s3/10fold_seed1/fold<k>.json ... plus --s1-augment
```

The two stages use these settings:
- **Stage 1**: Adam 2e-4, batch 64, 80 epochs.
- **Stage 2**: AdamW 1e-4 with cosine decay and 3 warmup epochs, batch 64, 20 epochs, context L = 7.
- **Checkpoint selection**: on ISRUC-S1, the checkpoint with the best validation κ in each stage. On
  ISRUC-S3 there is no validation subject, so the last epoch is used.

Each fold writes `test_report.json` (all test epochs). To get the paper's metrics:

```bash
python scripts/predict_folds.py --root <run>     # -> <run>/predictions_test.npz
python scripts/subset_metrics.py                 # paper tables, last 30 epochs of each recording excluded
```

`run_paper.ps1` runs every experiment of the paper in sequence and then writes the tables and
figures:
- the two main runs;
- the ablations;
- the graph variants (fully connected, random 4- and 3-regular graphs redrawn per epoch);
- the context lengths L = 3–21;
- the three-branch encoder.

All ISRUC-S1 variants except the three-branch encoder reuse the stage-1 encoders of the main run.

The run folders are named after the settings. In this naming, `s1nocw` / `s2nocw` mean no class
weights in stage 1 / stage 2, `s2fd05` means feature dropout 0.5, and `abl_<x>` marks an ablation.

## Data source

ISRUC-Sleep: S. Khalighi, T. Sousa, J. M. Santos, U. Nunes, *ISRUC-Sleep: A comprehensive public
dataset for sleep researchers*, Computer Methods and Programs in Biomedicine 124 (2016) 180–192.

The paper describing SleepSTGTN is under review; the citation will be added here.
