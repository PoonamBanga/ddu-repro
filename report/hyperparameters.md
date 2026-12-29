# Hyperparameters: paper vs official code vs this study

The official-code column was checked against github.com/omegafragger/DDU (branch `main`) in
November 2026. The paper column is from arXiv 2102.11582 v3, appendix D.2, where stated.
**Re-check both yourself before submitting the report.** Open each file, confirm the value,
and fill in any blank cells.

| Setting | Paper (v3) | Official code | This study |
|---|---|---|---|
| Architecture (CIFAR-10) | WideResNet-28-10 (Table 1) | `--model wide_resnet` in README command | **ResNet-18** (their `net/resnet.py` design): deviation for compute |
| Optimiser | SGD, momentum 0.9 (D.2) | SGD, momentum 0.9, nesterov False (`utils/args.py`, `train.py`) | same |
| Learning rate / schedule | 0.1, ÷10 at 150 and 250 (D.2) | 0.1; MultiStepLR [150, 250], gamma 0.1 | same |
| Epochs | 350 (D.2) | 350 | same |
| Batch size | not stated in D.2 | 128 | same |
| Weight decay | not stated in D.2 | 5e-4, on all parameters | same |
| Loss | | `F.cross_entropy`, mean reduction (`utils/train_utils.py`) | same |
| Train/val split | | 45,000 / 5,000 (`val_size=0.1`, seeded by run seed) | 45,000 / 5,000 (`--holdout 5000`); different random indices |
| Augmentation | | RandomCrop(32, pad 4) + HorizontalFlip | same |
| Normalisation | | mean (0.4914, 0.4822, 0.4465), std (0.2023, 0.1994, 0.2010) | same |
| SN coefficient | 3 (D.1, chosen by cross-validation on Dirty-MNIST) | 3.0 (`--coeff`) | 3.0 |
| SN power iterations | 1 | 1 | 1 |
| SN for 3×3 convs | Gouk et al. approximate operator norm | `spectral_norm_conv_inplace.py`: conv operator, input-size aware, `W / (max(1, σ/c) + 1e-5)` | reimplemented the same way (`ddu/models.py`) |
| SN for 1×1 convs | exact | `spectral_norm_fc.py`: reshaped matrix, `W / max(1, σ/c)` | same |
| SN on BatchNorm / final linear | | no / no | no / no |
| `-mod`: activation | leaky ReLU, p = 0.01 (C.1) | `F.leaky_relu` (default slope 0.01) | same |
| `-mod`: shortcut | strided average pooling (C.1) | `AvgPoolShortCut`: avg-pool + zero-pad channels | same |
| GDA covariance | per class | full per-class (`utils/gmm_utils.py`) | same |
| GDA jitter | | try 0, double-tiny, 1e-308 … 1e-1 in order | same list (+1, 10, 100 as last resort) |
| Epistemic score | GMM density | logsumexp of class log-densities, no prior | log-density with class priors (constant shift with balanced classes) |
| Aleatoric score | softmax entropy | softmax entropy | same |
| ECE: before or after temperature scaling | **After** for Table 1: §4.2 says it reports "test set ECE after temperature scaling". How the temperature is tuned is not stated. Appendix F.6, Table 11 gives Softmax WRN-28-10 ECE 2.29 ± 0.02 (with SN: 2.23 ± 0.03) at the same accuracy as Table 1 (95.98), with no word on temperature scaling. My reading, not stated in the paper: Table 11 is before scaling | **Both**: `ece` before and `t_ece` after, both saved (`evaluate.py`). Temperature from a grid T = 0.1, 0.2, …, 10.0 minimising NLL on the 5k validation split (`utils/temperature_scaling.py`). 15 equal-width bins (`metrics/calibration_metrics.py`) | **Before only**: `test_ece` in `evaluate.py`, no temperature scaling; 15 equal-width bins, same bin edges. So my 2.55 % (`sn_seed0`) compares with Table 11's 2.23–2.29, not with Table 1's 0.85 |
| Ensemble size | 5 | 5 | **3** (deviation for compute) |
| Runs averaged | 25 (Table 1 caption) | `--runs` default 5 | **3 seeds** (deviation) |

## Target numbers (paper v3, Table 1, WideResNet-28-10, CIFAR-10)

| Method | Accuracy | ECE | AUROC SVHN | AUROC CIFAR-100 |
|---|---|---|---|---|
| Softmax | 95.98 ± 0.02 | 0.85 ± 0.02 | 94.44 ± 0.43 | 89.39 ± 0.06 |
| DDU (SN, GMM density) | 95.97 ± 0.03 | 0.85 ± 0.04 | 97.86 ± 0.19 | 91.34 ± 0.04 |
| 5-Ensemble (predictive entropy) | 96.59 ± 0.02 | 0.76 ± 0.03 | 97.73 ± 0.31 | 92.13 ± 0.02 |
| 5-Ensemble (mutual information) | | | 97.18 ± 0.19 | 91.33 ± 0.03 |

Discrepancy to mention: the official README lists DDU's CIFAR-10 vs SVHN AUROC as 98.09 ± 0.10,
while paper v3 Table 1 says 97.86 ± 0.19. With ResNet-18 instead of WRN-28-10, expect
somewhat different absolute numbers. The claims are about the *pattern* (DDU ≈ ensemble;
SN matters), so judge reproduction against the pattern.

## Target numbers: Claim 3 (paper v3, Table 9, Dirty-MNIST)

ECE on the Dirty-MNIST test set; AUROC for Dirty-MNIST test (in-distribution) vs Fashion-MNIST (OOD).
No ± given.

| Model | ECE | AUROC softmax entropy | AUROC feature density |
|---|---|---|---|
| LeNet | 2.22 | 84.23 | 71.41 |
| VGG-16 | 2.11 | 84.04 | 89.01 |
| ResNet-18 + SN (DDU) | 2.34 | 83.01 | 99.91 |

Dirty-MNIST settings (paper appendix D.1 and the official code):

| Setting | Paper | Official code | This study |
|---|---|---|---|
| Epochs | 50 | 350 (default; README passes none) | 50 |
| LR schedule | 0.1, ÷10 at 25 and 40 | ÷10 at 150 and 250 | ÷10 at 25 and 40 |
| Optimiser | SGD, momentum 0.9 | SGD, momentum 0.9, weight decay 5e-4 | same as the code |
| Batch size | not given | 128 | 128 |
| SN coefficient | 3 | 3.0 | 3.0 |
| `-mod` | not given | off in the README command | off |
| Validation split | not given | 10% of 120k, `val_seed=1` | 12k, seeded by the run seed |
| Ambiguous-MNIST noise | not given | none (DDU's copy of the loader) | none |

