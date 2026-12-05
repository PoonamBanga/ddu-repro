# A Reproducibility Study of Deep Deterministic Uncertainty (DDU)

Independent check of three claims from Mukhoti, van Amersfoort, Torr & Gal,
*Deep Deterministic Uncertainty: A New Simple Baseline*, CVPR 2023 (arXiv 2102.11582).
Official code: github.com/omegafragger/DDU.

| Claim | What we test | Script |
|---|---|---|
| 1 | Feature density from a spectrally normalised network detects OOD (CIFAR-10 vs SVHN, vs CIFAR-100) about as well as a deep ensemble | `evaluate.py`, `evaluate_ensemble.py` |
| 2 | Spectral normalisation is necessary; without it, density degrades | `evaluate.py` on the no-SN runs |
| 3 | Softmax entropy captures aleatoric uncertainty, feature density captures epistemic | **To do:** needs Dirty-MNIST (see below) |

## Status

- [x] Implementation matched to the official code (see `report/hyperparameters.md`). Re-check it yourself.
- [ ] 6 training runs (SN / no SN × 3 seeds) on Kaggle
- [ ] Evaluate each run, then the ensemble
- [ ] Claim 3 experiment
- [ ] Write `report/REPORT.md`

## Layout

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
notebooks/kaggle_train.ipynb   runs the GPU steps on Kaggle
report/                        hyperparameter comparison, paper target numbers, report template
tests/                         CPU unit tests (pytest), incl. exact checks of the spectral norm bound
```

## Running it

**On your Mac** (code and tests only):

```bash
cd ~/research/ddu-reproduction
../.venv/bin/pytest -q
../.venv/bin/python scripts/train.py --spectral-norm --mod --epochs 1 --limit 256 --out runs/smoke   # CPU smoke test
```

**On Kaggle** (training): push this folder to a public GitHub repo, then open
`notebooks/kaggle_train.ipynb` on Kaggle. Turn on *GPU* and *Internet* in the
notebook settings (Internet needs a phone-verified Kaggle account).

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
```

**Time budget:** 350 epochs of ResNet-18 with mixed precision. The conv spectral norm
adds two extra convolutions per layer per step, so measure the first run's time per epoch
(printed as `elapsed_s`) before planning the quota. Training resumes from `last.pt` if a
session ends.

## Deviations from the paper (put all of these in the report)

1. **Architecture:** ResNet-18 instead of WideResNet-28-10 (compute).
2. **Ensemble:** 3 members instead of 5; **3 seeds** instead of 25 runs.
3. **Train/val split:** 45k/5k like the official code, but with different random indices.
4. **Density:** we include class priors in the mixture; the official code does not. With
   balanced CIFAR-10 classes this is a constant shift and does not change AUROC.
5. **Paper vs README:** the official README's SVHN AUROC for DDU (98.09) differs from paper v3
   (97.86). Say which one you compare against.

## Claim 3 (not built yet)

The official README says to download Ambiguous-MNIST (`amnist_labels.pt`, `amnist_samples.pt`)
from the `data-v0.6.0` release of github.com/BlackHC/ddu_dirty_mnist. Dirty-MNIST = MNIST +
Ambiguous-MNIST; OOD = Fashion-MNIST. Paper appendix D.1 training: 50 epochs, SGD momentum
0.9, LR 0.1 dropped at epochs 25 and 40, SN coefficient 3. The official README trains
ResNet-18 there with `-sn --coeff 3.0` (no `-mod`). The official `evaluate.py` has no
Dirty-MNIST path; the figure comes from a notebook. The expected pattern: softmax entropy is
high on ambiguous digits *and* on OOD, while feature density is low only on OOD.

## Using this in Project 1

`ddu/gmm.py` is copied verbatim into `failure-transfer/ftransfer/gmm.py`. The
ImageNet models in Project 1 were not trained with spectral normalisation, so
there it is "DDU-style feature density", not DDU. Say so in the paper.
