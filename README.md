# A Reproducibility Study of Deep Deterministic Uncertainty (DDU)

An independent check of the main claims of Mukhoti, van Amersfoort, Torr & Gal,
*Deep Deterministic Uncertainty: A New Simple Baseline*, CVPR 2023
([arXiv 2102.11582](https://arxiv.org/abs/2102.11582)).
Official code: [github.com/omegafragger/DDU](https://github.com/omegafragger/DDU).

**In one line:** DDU says a single network can estimate uncertainty about as well as a deep
ensemble, provided its feature space is well behaved (spectral normalisation + residual
connections) and you fit a Gaussian density on its features. This repo re-implements that with
ResNet-18 on CIFAR-10 and checks whether the claims hold.

## Contents

- [Claims tested](#claims-tested)
- [Status](#status)
- [Results](#results)
- [How to run](#how-to-run)
- [Differences from the paper](#differences-from-the-paper)
- [Problems & fixes log](#problems--fixes-log)
- [Repository layout](#repository-layout)
- [Claim 3: Dirty-MNIST (not built yet)](#claim-3-dirty-mnist-not-built-yet)

## Claims tested

| Claim | What we test | Script |
|---|---|---|
| 1 | Feature density from a spectrally normalised network detects OOD (CIFAR-10 vs SVHN, vs CIFAR-100) about as well as a deep ensemble | `evaluate.py`, `evaluate_ensemble.py` |
| 2 | Spectral normalisation is necessary; without it, density-based OOD detection gets worse | `evaluate.py` on the no-SN runs |
| 3 | Softmax entropy captures aleatoric uncertainty, feature density captures epistemic | **To do:** needs Dirty-MNIST (see the last section) |

## Status

- [x] Implementation matched to the official code (see [`report/hyperparameters.md`](report/hyperparameters.md))
- [x] Unit tests pass on CPU (20 tests)
- [x] First training run (`sn_seed0`) on Kaggle, measure time per epoch (~23.6 s/epoch on a T4, ~2.6 h per run)
- [ ] Remaining 5 training runs (SN / no SN × 3 seeds)
- [ ] Evaluate each run, then the ensemble, then summarise
- [ ] Claim 3 experiment
- [ ] Write [`report/REPORT.md`](report/REPORT.md)

## Results

Every number here is copied from the output of a script, never typed by hand. The paper's target
numbers are in
[`report/hyperparameters.md`](report/hyperparameters.md#target-numbers-paper-v3-table-1-wideresnet-28-10-cifar-10).

### Preliminary, 1 of 3 seeds

Only `sn_seed0` has finished; the no-SN runs and the ensemble are still to come, so there is no
spread across seeds and no comparison for Claims 1 and 2 yet. Output of
`python scripts/summarise.py results/sn_seed0 --label "ResNet-18 + SN"`, unedited (values in %):

```
ResNet-18 + SN (n=1 runs)
  test_accuracy                                     95.17 ±   n/a
  test_ece                                           2.55 ±   n/a
  auroc[svhn_test][softmax_entropy]                 95.08 ±   n/a
  auroc[svhn_test][msp]                             94.53 ±   n/a
  auroc[svhn_test][gda_density]                     96.82 ±   n/a
  auroc[cifar100_test][softmax_entropy]             89.16 ±   n/a
  auroc[cifar100_test][msp]                         88.88 ±   n/a
  auroc[cifar100_test][gda_density]                 90.45 ±   n/a
```

Our ECE is computed **before** temperature scaling, while the paper's Table 1 ECE is **after** it,
so the two are not comparable; see the ECE row in
[`report/hyperparameters.md`](report/hyperparameters.md).

Figures from `python scripts/plot.py runs/sn_seed0`. Rerun it with every finished run (see
[How to run](#how-to-run)) and the figures fill in:

![Training curves](report/figures/training.png)

*Training loss (log scale), training accuracy and test accuracy per epoch, from each run's
`log.jsonl`. SN runs in blue, no-SN runs in orange, seeds in different line styles. Dotted lines:
learning-rate drops.*

![GDA log-density histograms](report/figures/gda_density.png)

*GDA log-density of the penultimate features on CIFAR-10 test (in-distribution), SVHN and
CIFAR-100 (out-of-distribution), with the Gaussians fitted on the 45k training images. One panel
per run: SN in the top row, no SN below it (Claim 2).*

![sn_seed0 ROC curves](report/figures/roc_sn_seed0.png)

*ROC curves for detecting OOD inputs with softmax entropy, max softmax probability and GDA density.
The AUROCs in the legends are recomputed from the cached features and checked against
`results/sn_seed0/results.json`.*

The AUROC summary for Claims 1 and 2 (mean ± std over seeds for SN vs no SN vs the ensemble,
`report/figures/auroc_summary.png`) is drawn once the no-SN runs and the ensemble are evaluated.

## How to run

### On a laptop (code and tests only)

```bash
pip install -r requirements.txt
pytest -q
python scripts/train.py --spectral-norm --mod --epochs 1 --limit 256 --out runs/smoke   # CPU smoke test
```

### On Kaggle (training)

Open [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb) on Kaggle. In the notebook
settings turn on **GPU** and **Internet** (Internet needs a phone-verified Kaggle account).
Set `RUN` in the first cell, then **Save Version → Save & Run All (Commit)**. Download
`runs/` and `results/` from the version's Output tab.

To skip the dataset downloads (~1 h), attach an input that has `cifar-10-python.tar.gz` next to
the other dataset files, such as the output of version 1 of the notebook. A `%%bash` cell finds it,
copies that folder to `/kaggle/temp/data`, and the train and evaluate cells pass
`--data-dir /kaggle/temp/data`. Data there is not saved as output.

The six runs. Both arms use `--mod`, as in the official DDU command, so only SN differs:

```bash
for seed in 0 1 2; do
  python scripts/train.py --spectral-norm --mod --seed $seed --out runs/sn_seed$seed
  python scripts/train.py                 --mod --seed $seed --out runs/nosn_seed$seed
done
```

Then evaluate each run, then the ensemble of the three no-SN runs:

```bash
python scripts/evaluate.py --ckpt runs/sn_seed0/final.pt --out results/sn_seed0
# ...repeat for all six...
python scripts/evaluate_ensemble.py --members results/nosn_seed0 results/nosn_seed1 results/nosn_seed2 --out results/ensemble_nosn
python scripts/summarise.py results/sn_seed* --label "ResNet-18 + SN"
python scripts/summarise.py results/nosn_seed* --label "ResNet-18, no SN"
python scripts/plot.py runs/sn_seed* runs/nosn_seed* --ensemble results/ensemble_nosn   # -> report/figures/
```

`runs/*/log.jsonl` is committed; checkpoints (`*.pt`) and cached features
(`results/*/features/`) are not.

**Time budget:** 350 epochs of ResNet-18 with mixed precision. The conv spectral norm adds two
extra convolutions per layer per step, so check the first run's time per epoch (`elapsed_s` in
`log.jsonl`) before planning the rest of the GPU quota. Kaggle sessions stop after 12 hours.

## Differences from the paper

All of these go in the report.

1. **Architecture:** ResNet-18 instead of WideResNet-28-10, to save compute.
2. **Ensemble:** 3 members instead of 5; **3 seeds** instead of 25 runs.
3. **Train/val split:** 45k/5k like the official code, but different random indices. The Gaussian
   density is fitted on the same 45k training images, as in the official code.
4. **Density:** we include class priors in the mixture; the official code does not. With balanced
   CIFAR-10 classes this is a constant shift and does not change AUROC.
5. **Paper vs official README:** the README's SVHN AUROC for DDU (98.09) differs from paper v3
   (97.86). The report must say which one we compare against.
6. **Mixed precision:** we train with float16 autocast to save GPU time; the official code does
   not. The spectral norm itself is always computed in float32.

## Problems & fixes log

Every problem we hit, what caused it and how it was fixed. Newest first.

| Date | Problem | Cause | Fix | Status |
|---|---|---|---|---|
| 13 Dec 2026 | The `sn_seed0` Kaggle session spent ~1 h downloading datasets, and its output was 1.1 GB | `train.py` and `evaluate.py` downloaded the datasets into `/kaggle/working/data` from slow servers: CIFAR-10 took 19 min (~147 kB/s) before training, and CIFAR-100 took 44 min (~65 kB/s) during evaluation (SVHN test: 17 s), per the kernel log. Everything under `/kaggle/working` is saved as output, so `data/` (787 MB) went into the version's output | A `%%bash` cell in the notebook finds an attached Kaggle input by `cifar-10-python.tar.gz` (e.g. version 1's output) and copies its folder to `/kaggle/temp/data`, which is not saved; the train and evaluate cells pass `--data-dir /kaggle/temp/data`. With no input attached the scripts download into the same folder | Fixed in the notebook; not yet tested on Kaggle |
| 8 Dec 2026 | Kaggle CLI wouldn't log in with the new API token: `Could not find kaggle.json` | Kaggle now issues `KGAT_...` access tokens (saved in `~/.kaggle/access_token`), but only newer `kaggle` releases read them. Those need Python ≥ 3.11, so pip in the Python 3.9 venv installed the old 1.7.4.5, which only knows `kaggle.json`. The newer release (2.2.5) also failed to import because it uses the `six` package without listing it as a dependency | Install the CLI outside the venv with its own Python: `uv tool install --python 3.12 --with six kaggle` | Fixed |
| 5 Dec 2026 | Resuming a run on Kaggle would restart from epoch 0 | Each Kaggle "Save & Run All" starts with an empty `/kaggle/working`, so `last.pt` from the previous session is gone | Not needed unless one run takes more than 12 h. If it does: attach the previous version's output as an input and copy `last.pt` back before training | Not needed: `sn_seed0` took ~2.6 h on a T4 (8 Dec) |
| 5 Dec 2026 | Gaussian density fitted on all 50k CIFAR-10 training images, including the 5k the model never trained on | `evaluate.py` loaded the full training set; the official code fits on the 45k training split only | `evaluate.py` rebuilds the 45k split from the seed and holdout saved in the checkpoint; `train.py` and `evaluate.py` share one helper (`ddu.data.train_indices`); 4 new tests | Fixed in `c4a9d2e` |
| 26 Nov 2026 | Training on a Mac GPU (Apple MPS) reported a loss of exactly 0, silently | `non_blocking=True` copies to MPS can read memory that was already freed, so the labels were garbage | Use `non_blocking` only on CUDA | Fixed before first commit |
| 26 Nov 2026 | Resuming training from `last.pt` crashed | `torch.load(..., map_location=device)` moved the saved CPU random-number state onto the GPU, and `torch.set_rng_state` only accepts a CPU tensor | Move it back with `.cpu()` before restoring | Fixed before first commit |

## Repository layout

```
ddu/
  models.py     ResNet-18 as in the official net/resnet.py: conv-operator spectral norm for 3x3
                convs, matrix SN for 1x1, optional "-mod" (LeakyReLU + avg-pool shortcuts)
  gmm.py        class-conditional Gaussian density (shared with failure-transfer)
  data.py       CIFAR-10 / SVHN / CIFAR-100 loaders, official normalisation, 45k/5k split
  metrics.py    entropy, AUROC, ECE
  utils.py      seeding, checkpoint loading, feature extraction
scripts/
  train.py              one training run (resumable)
  evaluate.py           accuracy, ECE, OOD AUROC; caches logits and features
  evaluate_ensemble.py  deep-ensemble baseline from cached logits
  summarise.py          mean ± std over seeds
  plot.py               training curves, GDA density histograms, ROC curves, AUROC summary
                        for any set of runs -> report/figures/
notebooks/kaggle_train.ipynb   runs the GPU steps on Kaggle
report/                        hyperparameter comparison, paper target numbers, report template
report/figures/                PNGs from scripts/plot.py
runs/<run>/log.jsonl           per-epoch training log (the only file from runs/ in git)
tests/                         CPU unit tests (pytest), incl. exact checks of the spectral norm bound
```

## Claim 3: Dirty-MNIST (not built yet)

The official README says to download Ambiguous-MNIST (`amnist_labels.pt`, `amnist_samples.pt`)
from the `data-v0.6.0` release of github.com/BlackHC/ddu_dirty_mnist. Dirty-MNIST = MNIST +
Ambiguous-MNIST; OOD = Fashion-MNIST. Paper appendix D.1 training: 50 epochs, SGD momentum
0.9, LR 0.1 dropped at epochs 25 and 40, SN coefficient 3. The official README trains
ResNet-18 there with `-sn --coeff 3.0` (no `-mod`). The official `evaluate.py` has no
Dirty-MNIST path; the figure comes from a notebook. The expected pattern: softmax entropy is
high on ambiguous digits *and* on OOD, while feature density is low only on OOD.

## Use in the failure-transfer project

`ddu/gmm.py` is copied verbatim into
[failure-transfer](https://github.com/PoonamBanga/failure-transfer) (`ftransfer/gmm.py`). The
ImageNet models there were not trained with spectral normalisation, so there it is "DDU-style
feature density", not DDU.

## License

MIT, see [LICENSE](LICENSE).
