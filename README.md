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
- [Claim 3: Dirty-MNIST](#claim-3-dirty-mnist)

## Claims tested

| Claim | What we test | Script |
|---|---|---|
| 1 | Feature density from a spectrally normalised network detects OOD (CIFAR-10 vs SVHN, vs CIFAR-100) about as well as a deep ensemble | `evaluate.py`, `evaluate_ensemble.py` |
| 2 | Spectral normalisation is necessary; without it, density-based OOD detection gets worse | `evaluate.py` on the no-SN runs |
| 3 | Softmax entropy captures aleatoric uncertainty (ambiguous digits), feature density captures epistemic (Fashion-MNIST) | `evaluate_dirty_mnist.py`, `plot_dirty_mnist.py` (see [Claim 3](#claim-3-dirty-mnist)) |

## Status

- [x] Implementation matched to the official code (see [`report/hyperparameters.md`](report/hyperparameters.md))
- [x] Unit tests pass on CPU (38 tests)
- [x] First training run (`sn_seed0`) on Kaggle, measure time per epoch (~23.6 s/epoch on a T4, ~2.6 h per run)
- [x] Second run (`nosn_seed0`): ~20.0 s/epoch on a T4, ~1.95 h of training
- [x] `nosn_seed1` (~18.4 s/epoch, ~1.8 h), `sn_seed2` (~22.4 s/epoch, ~2.2 h), `nosn_seed2` (~19.5 s/epoch, ~1.9 h)
- [ ] `sn_seed1`: queued on Kaggle (waiting for a GPU)
- [x] Evaluate the five finished runs and the 3-member no-SN ensemble
- [ ] Summarise and redraw the figures once `sn_seed1` is in
- [x] Claim 3 code: Dirty-MNIST data, 1-channel ResNet-18, evaluation and figures; tested end to end on fake data
- [ ] Claim 3: check the real Ambiguous-MNIST download, then the Dirty-MNIST runs (SN / no SN × 3 seeds)
- [ ] Write [`report/REPORT.md`](report/REPORT.md)

## Results

Every number here is copied from the output of a script, never typed by hand. The paper's target
numbers are in
[`report/hyperparameters.md`](report/hyperparameters.md#target-numbers-paper-v3-table-1-wideresnet-28-10-cifar-10).

### Five of six runs (`sn_seed1` still to come)

All three no-SN seeds and SN seeds 0 and 2 have finished. Until `sn_seed1` is in, the SN arm has
only two runs, so its spread is a rough guess. Output of
`python scripts/summarise.py results/sn_seed* --label "ResNet-18 + SN"` and
`python scripts/summarise.py results/nosn_seed* --label "ResNet-18, no SN"`, unedited (values in %):

```
ResNet-18 + SN (n=2 runs)
  test_accuracy                                     94.92 ±  0.35
  test_ece                                           2.77 ±  0.30
  auroc[svhn_test][softmax_entropy]                 94.57 ±  0.72
  auroc[svhn_test][msp]                             94.08 ±  0.64
  auroc[svhn_test][gda_density]                     94.78 ±  2.89
  auroc[cifar100_test][softmax_entropy]             88.80 ±  0.50
  auroc[cifar100_test][msp]                         88.56 ±  0.46
  auroc[cifar100_test][gda_density]                 90.09 ±  0.51
ResNet-18, no SN (n=3 runs)
  test_accuracy                                     95.09 ±  0.14
  test_ece                                           2.46 ±  0.12
  auroc[svhn_test][softmax_entropy]                 93.19 ±  2.67
  auroc[svhn_test][msp]                             92.76 ±  2.36
  auroc[svhn_test][gda_density]                     94.33 ±  1.69
  auroc[cifar100_test][softmax_entropy]             88.97 ±  0.11
  auroc[cifar100_test][msp]                         88.69 ±  0.09
  auroc[cifar100_test][gda_density]                 90.14 ±  0.03
```

Deep ensemble of the three no-SN runs, from `python scripts/evaluate_ensemble.py --members
results/nosn_seed0 results/nosn_seed1 results/nosn_seed2 --out results/ensemble_nosn`
(`results/ensemble_nosn/results.json`): accuracy 95.75 %, ECE 0.79 %, AUROC CIFAR-10 vs SVHN
95.87 (predictive entropy) / 94.35 (mutual information), CIFAR-10 vs CIFAR-100 91.34 / 90.03.

What this says so far:

- **GDA density beats softmax entropy** in every run except `sn_seed2` on SVHN.
- **Claim 1 (DDU ≈ ensemble) does not hold yet.** The 3-member ensemble is ahead of SN + GDA density
  by about 1.1 points on SVHN and 1.25 on CIFAR-100.
- **Claim 2 (SN is needed) is not supported yet.** SN and no SN are within noise of each other on
  both OOD sets. Paired by seed, SN is ahead with GDA density on SVHN by 1.79 (seed 0) and 0.34
  (seed 2).
- **Seed 2 is low in both arms on SVHN** (GDA density: `sn_seed2` 92.74, `nosn_seed2` 92.40, against
  95.03 to 96.82 for seeds 0 and 1). This is not an evaluation bug: refitting the Gaussians from the
  cached features gives the same AUROCs, no jitter was needed (`gda_jitter: 0.0`), and training was
  clean. In both seed-2 models the SVHN features simply sit closer to the CIFAR-10 class Gaussians.
  Since the seed sets both the initialisation and the 45k/5k split, the same seed hurts both arms.

Our ECE is computed **before** temperature scaling, while the paper's Table 1 ECE is **after** it,
so the two are not comparable; see the ECE row in
[`report/hyperparameters.md`](report/hyperparameters.md).

Figures from `python scripts/plot.py runs/sn_seed* runs/nosn_seed* --ensemble results/ensemble_nosn`:

![AUROC summary](report/figures/auroc_summary.png)

*OOD AUROC, mean ± std over seeds, for SN vs no SN (GDA density and softmax entropy) and the
3-member no-SN ensemble (one ensemble, so no error bar). Claims 1 and 2.*

![Training curves](report/figures/training.png)

*Training loss (log scale), training accuracy and test accuracy per epoch, from each run's
`log.jsonl`. SN runs in blue, no-SN runs in orange, seeds in different line styles. Dotted lines:
learning-rate drops.*

![GDA log-density histograms](report/figures/gda_density.png)

*GDA log-density of the penultimate features on CIFAR-10 test (in-distribution), SVHN and
CIFAR-100 (out-of-distribution), with the Gaussians fitted on the 45k training images. One panel
per run: SN in the top row, no SN below it (Claim 2).*

ROC curves for each run: [`sn_seed0`](report/figures/roc_sn_seed0.png),
[`sn_seed2`](report/figures/roc_sn_seed2.png), [`nosn_seed0`](report/figures/roc_nosn_seed0.png),
[`nosn_seed1`](report/figures/roc_nosn_seed1.png), [`nosn_seed2`](report/figures/roc_nosn_seed2.png).
The AUROCs in their legends are recomputed from the cached features and checked against each
run's `results.json`.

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

Claim 3, Dirty-MNIST. The official command trains ResNet-18 with `-sn --coeff 3.0` and no `-mod`;
the no-SN arm is our addition, as a contrast:

```bash
for seed in 0 1 2; do
  python scripts/train.py --dataset dirty_mnist --spectral-norm --seed $seed --out runs/dmnist_sn_seed$seed
  python scripts/train.py --dataset dirty_mnist                 --seed $seed --out runs/dmnist_nosn_seed$seed
done
python scripts/evaluate_dirty_mnist.py --ckpt runs/dmnist_sn_seed0/final.pt --out results/dmnist_sn_seed0
# ...repeat for all six...
python scripts/summarise.py results/dmnist_sn_seed* --label "Dirty-MNIST, ResNet-18 + SN"
python scripts/summarise.py results/dmnist_nosn_seed* --label "Dirty-MNIST, ResNet-18, no SN"
python scripts/plot_dirty_mnist.py runs/dmnist_sn_seed* runs/dmnist_nosn_seed*   # -> report/figures/dirty_mnist*.png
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
7. **Dirty-MNIST schedule:** 50 epochs, LR ÷10 at 25 and 40, as paper appendix D.1 says. The
   official README's command passes no epoch flags, so it would train for the code's default 350.
8. **Dirty-MNIST comparison models:** the paper's Figure 2 contrasts ResNet-18 + SN with LeNet and
   VGG-16 (no SN). We contrast it with the same ResNet-18 without SN instead, and do not train
   LeNet or VGG-16.
9. **Dirty-MNIST split:** 108k/12k like the official code (10% held out), but the split is seeded
   by the run seed (the official loader uses `val_seed=1`), as for CIFAR-10.

## Problems & fixes log

Every problem we hit, what caused it and how it was fixed. Newest first.

| Date | Problem | Cause | Fix | Status |
|---|---|---|---|---|
| 26 Dec 2026 | Version 4 of the Kaggle notebook (17 Dec) has no run in its output, so `sn_seed1` was never trained, although it looked like it had been | The log ends right after the dataset copy cell: training never started in that session | Started `sn_seed1` again; it is queued on Kaggle waiting for a GPU. Check each version's output for `runs/<name>/final.pt` before counting a run as done | Open: waiting for the GPU |
| 17 Dec 2026 | The `nosn_seed0` Kaggle session did not use the dataset fix from 13 Dec: its output again held the datasets (740 MB `data/`) | The checkpoint's saved arguments say `data_dir: /kaggle/working/data`, so `train.py` ran without `--data-dir /kaggle/temp/data`. The run cloned the fixed code (`56cc0f9`), but a Kaggle notebook's cells are whatever was last saved in Kaggle's editor, and pushing a new `kaggle_train.ipynb` to GitHub does not change them | Before the next run, replace the Kaggle notebook's cells with `notebooks/kaggle_train.ipynb` from the repo (File → Import Notebook) and attach version 1's output as an input; the `%%bash` cell should print `copied datasets from ...`. Download only `runs/` and `results/` from the Output tab | Fixed: the 24 Dec runs (`nosn_seed1`, `sn_seed2`, `nosn_seed2`) read from `/kaggle/temp/data` and their outputs hold no datasets |
| 17 Dec 2026 | `plot.py` printed `divide by zero` / `overflow` / `invalid value encountered in matmul` from `ddu/gmm.py` when refitting the Gaussians | A false warning from numpy 2.0 matmul with Apple's Accelerate BLAS on macOS, not a numerical problem: the scatter matrices are finite and agree with a float32 recomputation to ~1e-6 relative, it happens for both runs, and `plot.py`'s AUROCs match the `results.json` computed on Kaggle (OpenBLAS) | None needed; a newer numpy should drop the warning | Harmless |
| 17 Dec 2026 | Spectral norm of the last stage would be estimated for the wrong input size on 28x28 MNIST | `models.py` computed each block's size after a stride as `size // stride`: right for CIFAR-10's 32, 16, 8, but MNIST's 7x7 maps become 4x4 after a stride of 2, not 3x3. The power iteration would then bound the conv on 3x3 inputs | `math.ceil(size / stride)`, as the official `_make_layer`. No effect on CIFAR-10 (all sizes even); a test checks every layer's size for MNIST | Fixed before any Dirty-MNIST run |
| 13 Dec 2026 | The `sn_seed0` Kaggle session spent ~1 h downloading datasets, and its output was 1.1 GB | `train.py` and `evaluate.py` downloaded the datasets into `/kaggle/working/data` from slow servers: CIFAR-10 took 19 min (~147 kB/s) before training, and CIFAR-100 took 44 min (~65 kB/s) during evaluation (SVHN test: 17 s), per the kernel log. Everything under `/kaggle/working` is saved as output, so `data/` (787 MB) went into the version's output | A `%%bash` cell in the notebook finds an attached Kaggle input by `cifar-10-python.tar.gz` (e.g. version 1's output) and copies its folder to `/kaggle/temp/data`, which is not saved; the train and evaluate cells pass `--data-dir /kaggle/temp/data`. With no input attached the scripts download into the same folder | Fixed in the notebook; not yet tested on Kaggle (the `nosn_seed0` session still ran the old cells, see 17 Dec) |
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

Claim 3 adds `ddu/claim3.py` (its metrics, shared by the evaluate and plot scripts),
`scripts/evaluate_dirty_mnist.py` and `scripts/plot_dirty_mnist.py`; `train.py --dataset dirty_mnist`
trains the model, and `ddu/data.py` has the MNIST, Fashion-MNIST and Ambiguous-MNIST loaders.

## Claim 3: Dirty-MNIST

**Data.** Dirty-MNIST = MNIST + Ambiguous-MNIST (120k training, 70k test (image, label) pairs);
OOD = Fashion-MNIST. All three use MNIST's normalisation, and nothing is augmented, as in the
official code. Ambiguous-MNIST is downloaded on first use from the `data-v0.6.0` release of
github.com/BlackHC/ddu_dirty_mnist (the release the official README names): 12,000 images with 10
sampled labels each, the first 6,000 for training. As in the official loader, each image appears
once per label and no noise is added (BlackHC's own package adds noise with std 0.05 by default).
The md5 sums checked on download are the ones BlackHC's package pins for `data-v1.0.0`; the two
releases have files of the same sizes, but whether they are identical is **not checked yet**: if
they differ, the download stops with a checksum error.

**Model and training.** ResNet-18 as for CIFAR-10, with one input channel and the spectral norms
computed for 28x28 inputs, like the official `mnist=True` branch. Paper appendix D.1: 50 epochs,
SGD momentum 0.9, LR 0.1 ÷10 at epochs 25 and 40, SN coefficient 3. Batch size 128 and weight
decay 5e-4 are the official code's defaults (the paper does not give them). 12k of the 120k pairs
are held out.

**Evaluation** (`evaluate_dirty_mnist.py`). The Gaussians are fitted on the 108k (image, label)
pairs the run trained on. Each Ambiguous-MNIST image goes through the network once: its 10 copies
are identical inputs, so their scores are repeated where the official composition matters. In
`results.json`:

- `test_accuracy`, `test_ece`, `ood_auroc`: Dirty-MNIST test vs Fashion-MNIST, paper Table 9
  (DDU: ECE 2.34, AUROC 83.01 with softmax entropy, 99.91 with feature density). Our ECE is before
  temperature scaling.
- `claim3_auroc`: the pattern behind the claim. Entropy should separate ambiguous from clean MNIST
  digits (`mnist_vs_ambiguous` high) but not ambiguous digits from Fashion-MNIST
  (`ambiguous_vs_fashion_mnist` low); density should do the opposite.
- `claim3_spearman_vs_label_entropy` (not in the paper): over Ambiguous-MNIST test images, the rank
  correlation between each score and the entropy of the image's 10 sampled labels.

`plot_dirty_mnist.py` draws the paper's Figure 2 (entropy and log-density histograms per run).

**Things in the official code to know about:**

- The README's Dirty-MNIST command passes `--dataset dirty-mnist`, but `train.py` only knows
  `dirty_mnist`, so the command fails as written.
- With that command's defaults it would train for 350 epochs, not the paper's 50.
- Paper appendix B says Ambiguous-MNIST has 10k test images and Dirty-MNIST 20k test samples; the
  released data gives 6,000 test images × 10 labels, so 70k Dirty-MNIST test pairs.
- The official `evaluate.py` has no Dirty-MNIST path; Figure 2 comes from `notebooks/fig_1_plot.ipynb`.

## Use in the failure-transfer project

`ddu/gmm.py` is copied verbatim into
[failure-transfer](https://github.com/PoonamBanga/failure-transfer) (`ftransfer/gmm.py`). The
ImageNet models there were not trained with spectral normalisation, so there it is "DDU-style
feature density", not DDU.

## License

MIT, see [LICENSE](LICENSE).
