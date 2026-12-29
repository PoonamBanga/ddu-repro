# [Reproducibility] Deep Deterministic Uncertainty

Reproduction of Mukhoti, Kirsch, van Amersfoort, Torr & Gal, *Deep Deterministic Uncertainty: A New
Simple Baseline*, CVPR 2023 ([arXiv 2102.11582](https://arxiv.org/abs/2102.11582), v3). Official code:
[github.com/omegafragger/DDU](https://github.com/omegafragger/DDU). Code, logs and results for this
study: this repository. My results come from the scripts' output (`scripts/summarise.py`,
`results/*/results.json`, `runs/*/log.jsonl`), and differences are calculated from the rounded values.
The layer norms in section 3 were computed separately from the final checkpoints. The paper's numbers
are copied from the paper.

## Summary

I re-implemented DDU with ResNet-18 and trained eighteen models in total on free Kaggle T4 GPUs.
Twelve are the main runs: three seeds with spectral normalisation (SN) and three without, on each of
CIFAR-10 and Dirty-MNIST. The other six are CIFAR-10 models without residual connections, a follow-up
on Claim 2. The three main CIFAR-10 models without SN also form a 3-member deep ensemble. The outcome
in one line each:

| Claim | Reproduced? | In short |
|---|---|---|
| Feature density beats softmax entropy for OOD detection (part of Claims 1 and 3) | **Yes, but smaller** | density is ahead in 11 of 12 (run, OOD set) pairs, by 0.73 (SVHN) and 1.33 (CIFAR-100) points on average with SN; the paper reports 3.42 and 1.95 |
| 1. A single DDU model ≈ a deep ensemble | **No, but the gap is small** | the 3-member ensemble is ahead by 0.97 points on SVHN (within the seed spread) and 1.15 on CIFAR-100 (0.79 in the paper) |
| 2. Spectral normalisation is needed | **Not supported** | SN vs no SN differs by less than the seed-to-seed spread, with no consistent sign, with or without residual connections |
| 3. Entropy captures aleatoric, density epistemic uncertainty (Dirty-MNIST) | **Yes** | entropy separates ambiguous from clean digits (AUROC 96.8), density separates them from Fashion-MNIST (99.9) and not from clean digits (68.3); density AUROC vs Fashion-MNIST 99.90 against the paper's 99.91 |

On CIFAR-10 my absolute numbers are lower than the paper's across the board (accuracy 95.0 vs
96.0, DDU AUROC on SVHN 94.9 vs 97.9), as expected from the smaller ResNet-18 instead of
WideResNet-28-10. On Dirty-MNIST, where the paper also uses ResNet-18, my numbers match the paper's.
SN made no measurable difference on either dataset. Of the paper's two ingredients for a well-behaved
feature space, residual connections had a measurable effect on OOD detection in my setting and SN did not.

## 1. Scope of reproducibility

The paper's main claims, as I tested them:

1. **DDU ≈ ensemble.** The density of a spectrally normalised network's features, fitted with one
   Gaussian per class after training (GDA), detects out-of-distribution (OOD) inputs about as well
   as a deep ensemble, with one network and one forward pass. Tested on CIFAR-10 (in-distribution)
   vs SVHN (far OOD) and vs CIFAR-100 (near OOD).
2. **SN is needed.** Without spectral normalisation the feature space can collapse (OOD inputs land
   on top of training features), so density-based OOD detection should get worse.
3. **Two kinds of uncertainty.** Softmax entropy captures aleatoric uncertainty (ambiguous inputs)
   and feature density captures epistemic uncertainty (unfamiliar inputs). Tested on Dirty-MNIST
   (MNIST + Ambiguous-MNIST) with Fashion-MNIST as OOD.

Not tested: the paper's other architectures (WideResNet-28-10, VGG, DenseNet), the ImageNet
experiments, active learning, semantic segmentation, and the comparisons with DUQ, SNGP and other
single-model methods.

## 2. Methodology

**Code.** Written independently for this study, following the official code's design wherever the
paper is silent. The differences that matter are listed below; the full setting-by-setting
comparison of paper, official code and this study is in [`hyperparameters.md`](hyperparameters.md).

- **Model:** ResNet-18 as in the official `net/resnet.py`, with the official "-mod" option (leaky
  ReLU, average-pool shortcuts) in both arms for CIFAR-10. For Dirty-MNIST it is off in both arms, as
  in the official README command. Either way, the only difference between arms is SN.
- **Spectral normalisation:** coefficient 3, one power iteration per step. For 3×3 convolutions the
  norm is computed for the convolution as an operator on its actual input size (32, 16, 8, 4
  pixels), as in the official code; for 1×1 convolutions on the reshaped weight matrix. Not applied
  to BatchNorm or the final linear layer. Unit tests check that every layer's norm is capped at 3.
- **Training:** SGD, learning rate 0.1 (÷10 at epochs 150 and 250), momentum 0.9, weight decay
  5e-4, batch 128, 350 epochs, random crop + horizontal flip. 45,000 training images; 5,000 held
  out, chosen by the run's seed.
- **Uncertainty scores:** softmax entropy and maximum softmax probability (MSP) from the logits;
  GDA log-density from the 512 penultimate features, with a full covariance per class fitted on the
  same 45,000 training images, adding the official code's jitter values only if a covariance cannot
  be decomposed (it never needed any: `gda_jitter` is 0 for every CIFAR-10 run).
- **Ensemble:** the three no-SN models, scored with predictive entropy and mutual information of
  the averaged softmax.
- **Metrics:** test accuracy; ECE with 15 equal-width bins, **before** temperature scaling; OOD
  AUROC.

### Deviations from the paper

| What | Paper | This study | Why | Likely effect |
|---|---|---|---|---|
| Architecture | WideResNet-28-10 (~36M weights) | ResNet-18 (~11M) | compute | lower accuracy and AUROC; possibly a different feature space |
| Runs averaged | 25 | 3 seeds per arm | compute | wider, less certain error bars |
| Ensemble size | 5 | 3 | compute | a weaker ensemble baseline, which favours DDU in Claim 1 |
| ECE | after temperature scaling (Table 1) | before | simpler; method of tuning the temperature not given in the paper | my ECE compares with the paper's unscaled Table 11 (2.23–2.29), not Table 1 (0.85) |
| Precision | 32-bit | mixed 16/32-bit (SN always 32-bit) | speed | none expected |
| Class prior in the density | not used in the official code | used | it is part of GDA | none: a constant shift with balanced classes, AUROC unchanged |
| Dirty-MNIST epochs | 50 (appendix D.1) | 50 | the official README's command would train 350 | none |
| Dirty-MNIST contrast | LeNet and VGG-16 without SN | the same ResNet-18 without SN | isolates SN | answers a narrower question |

### Compute

One NVIDIA Tesla T4 on Kaggle per run. Training time per CIFAR-10 run, from `log.jsonl`:
SN 2.30, 2.17 and 2.18 h (22.3–23.6 s/epoch); no SN 1.95, 1.79 and 1.90 h (18.4–20.0 s/epoch).
SN costs about 17% more time per epoch. 12.3 GPU hours of CIFAR-10 training in total, plus a few
minutes of evaluation per run. The ensemble needs no extra training.

Dirty-MNIST, 50 epochs per run, all six in one Kaggle session: SN 37.2–37.3 min per run
(~44.7 s/epoch), no SN 28.8–28.9 min (~34.6 s/epoch), so SN costs about 29% more per epoch here.
3.3 GPU hours of training. The six runs without residual connections: SN 2.39–2.44 h, no SN
1.77–1.85 h per run, 12.7 GPU hours. **28.3 GPU hours of training for the whole study.**

## 3. Results

### CIFAR-10 (Claims 1 and 2)

Mean ± standard deviation over three seeds (`scripts/summarise.py`), in %. Paper: Table 1,
WideResNet-28-10, 25 runs.

| Model, score | Accuracy | ECE | AUROC SVHN | AUROC CIFAR-100 |
|---|---|---|---|---|
| **This study, SN + GDA density (DDU)** | 95.01 ± 0.29 | 2.65 ± 0.29 | 94.90 ± 2.05 | 90.19 ± 0.40 |
| This study, SN + softmax entropy | | | 94.17 ± 0.85 | 88.86 ± 0.37 |
| This study, no SN + GDA density | 95.09 ± 0.14 | 2.46 ± 0.12 | 94.33 ± 1.69 | 90.14 ± 0.03 |
| This study, no SN + softmax entropy | | | 93.19 ± 2.67 | 88.97 ± 0.11 |
| This study, 3-ensemble, predictive entropy | 95.75 | 0.79 | 95.87 | 91.34 |
| This study, 3-ensemble, mutual information | | | 94.35 | 90.03 |
| Paper, DDU | 95.97 ± 0.03 | 0.85 ± 0.04 | 97.86 ± 0.19 | 91.34 ± 0.04 |
| Paper, softmax entropy | 95.98 ± 0.02 | 0.85 ± 0.02 | 94.44 ± 0.43 | 89.39 ± 0.06 |
| Paper, 5-ensemble, predictive entropy | 96.59 ± 0.02 | 0.76 ± 0.03 | 97.73 ± 0.31 | 92.13 ± 0.02 |

Per run (GDA density AUROC, SVHN / CIFAR-100): `sn_seed0` 96.82 / 90.45, `sn_seed1` 95.13 / 90.38,
`sn_seed2` 92.74 / 89.73, `nosn_seed0` 95.03 / 90.15, `nosn_seed1` 95.55 / 90.16, `nosn_seed2`
92.40 / 90.11.

![AUROC summary](figures/auroc_summary.png)

**Density vs softmax.** GDA density has a higher AUROC than softmax entropy in 11 of the 12
(run, OOD set) pairs; the exception is `sn_seed2` on SVHN (92.74 vs 94.06). This is the direction
the paper reports, but the margin is smaller on SVHN: +0.73 points with SN, against +3.42 in the
paper.

**Claim 1, DDU vs ensemble: not reproduced, but the gap is small.** My 3-member ensemble beats DDU by 0.97 points on
SVHN and 1.15 on CIFAR-100. On SVHN that is inside DDU's seed spread (± 2.05), on CIFAR-100 it is
about three standard deviations. In the paper DDU matches a 5-member ensemble on SVHN (97.86 vs
97.73) and trails it by 0.79 on CIFAR-100. My ensemble is smaller than the paper's, which should
make it *easier* for DDU to match it, so the gap is not explained by ensemble size. Still, the SVHN
gap could be seed noise, and the CIFAR-100 gap is only 0.36 points larger than the paper's.

**Claim 2, SN needed: not supported.** With GDA density, SN minus no SN, paired by seed, is +1.79,
−0.42 and +0.34 on SVHN and +0.30, +0.22 and −0.38 on CIFAR-100. The mean differences (+0.57 and
+0.05) are well inside the seed-to-seed spread. The density histograms show no sign of collapse
without SN: in every run the SVHN and CIFAR-100 densities sit clearly below CIFAR-10's.

![GDA log-density histograms](figures/gda_density.png)

**Follow-up: without residual connections.** The paper relies on residual connections and SN
together, so ResNet-18's residual connections might be what makes SN unnecessary here. To test that
I removed every shortcut and retrained both arms with the same three seeds. The shortcuts have no
parameters, so the network keeps the same weights and initialisation. This is not in the paper.

| Without residual connections | Accuracy | ECE | AUROC SVHN | AUROC CIFAR-100 |
|---|---|---|---|---|
| SN + GDA density | 94.64 ± 0.17 | 3.45 ± 0.15 | 92.79 ± 0.49 | 89.10 ± 0.16 |
| SN + softmax entropy | | | 91.68 ± 1.33 | 85.12 ± 0.34 |
| no SN + GDA density | 94.62 ± 0.04 | 3.52 ± 0.07 | 92.28 ± 1.22 | 89.23 ± 0.20 |
| no SN + softmax entropy | | | 91.55 ± 1.68 | 85.50 ± 0.47 |

SN still makes no difference: SN minus no SN with GDA density, paired by seed, is +0.66, +1.45 and
−0.59 on SVHN and +0.23, −0.39 and −0.22 on CIFAR-100. The mean differences (+0.51 and −0.12) are
about the same as with residual connections (+0.57 and +0.05). So the residual connections are not
what makes SN unnecessary in my setting.

The residual connections do help on their own. Without them density AUROC on CIFAR-100 is lower in
all six seed-by-seed comparisons, by 1.08 (SN) and 0.92 (no SN) points on average. On SVHN it is
lower by about 2 points on average in both arms, but the seeds vary from 4.63 lower to 0.86 higher.
Softmax entropy loses more on CIFAR-100 (3.75 and 3.47 points), so density's lead there grows from
about 1.3 to about 4 points.

![GDA log-density without residual connections](figures/no_residual/gda_density.png)

**Conclusion of the follow-up.** The paper names two ingredients for a well-behaved feature space,
residual connections and SN. In my setting I could only measure an effect from the first one:
removing the residual connections lowers density AUROC in 11 of 12 seed-by-seed comparisons (all but `nosn_seed2` on
SVHN), while adding SN changes nothing consistently, with or without them. With three
seeds I cannot rule out a small effect of SN. Removing the residual connections also costs
about 0.4 points of accuracy, so part of the drop may come from a weaker network overall rather than
from its feature space.

**The SN limit is rarely reached.** SN here only rescales a layer whose norm exceeds the coefficient
of 3. In the final weights of the three CIFAR-10 SN runs that is true for 0, 0 and 1 of the 17
convolutions (largest norms 2.80, 2.78 and 3.20), and for none in the three Dirty-MNIST SN runs.
So at the end of training the SN models with residual connections are almost unconstrained, which may
be part of why SN makes no difference there. Without residual connections the limit is reached in 4
of 17 convolutions in all three runs (largest norms 3.69, 3.63 and 3.59), and SN still does not
help. I looked only at the final weights, so SN could have acted more earlier in training.

**Seed 2 is low in both arms on SVHN** (92.74 with SN, 92.40 without, against 95.03–96.82 for seeds
0 and 1). It is not an evaluation error: refitting the Gaussians from the cached features gives the
same AUROCs, no jitter was needed, and training was clean. The seed fixes both the initialisation
and the 45k/5k split, so it affects both arms the same way. With only three seeds, one such seed
dominates the SVHN error bars.

**Accuracy and calibration.** Accuracy is about 1 point below the paper's (95.0 vs 96.0), as
expected from the smaller model. My ECE before temperature scaling (2.46–2.65) is close to the
paper's unscaled numbers in appendix Table 11 (2.23–2.29) and cannot be compared with Table 1's
0.85, which is after temperature scaling. The ensemble's ECE (0.79) is much lower than any single
model's, the usual benefit of averaging.

![Training curves](figures/training.png)

### Dirty-MNIST (Claim 3)

Mean ± standard deviation over three seeds (`scripts/summarise.py`), in %. Paper: Table 9,
ResNet-18 + SN. "Dirty-MNIST test" is MNIST test plus Ambiguous-MNIST test (70k pairs).

| Model, score | Dirty-MNIST test acc. | MNIST test acc. | ECE | AUROC Dirty-MNIST vs Fashion-MNIST |
|---|---|---|---|---|
| **This study, SN + GDA density (DDU)** | 83.53 ± 0.06 | 99.45 ± 0.05 | 1.50 ± 0.29 | 99.90 ± 0.03 |
| This study, SN + softmax entropy | | | | 80.72 ± 4.29 |
| This study, no SN + GDA density | 83.54 ± 0.08 | 99.52 ± 0.04 | 1.64 ± 0.11 | 99.88 ± 0.01 |
| This study, no SN + softmax entropy | | | | 77.59 ± 2.82 |
| Paper, DDU | | | 2.34 | 99.91 |
| Paper, softmax entropy | | | | 83.01 |

The pattern behind the claim (`claim3_auroc`, in %): which score separates which pair of test sets.

| Score | Clean MNIST vs Ambiguous-MNIST (aleatoric) | Ambiguous-MNIST vs Fashion-MNIST (epistemic) |
|---|---|---|
| SN, softmax entropy | **96.75 ± 0.28** | 77.78 ± 4.85 |
| SN, GDA density | 68.27 ± 3.84 | **99.91 ± 0.03** |
| no SN, softmax entropy | **96.79 ± 0.12** | 74.12 ± 3.22 |
| no SN, GDA density | 70.21 ± 1.76 | **99.89 ± 0.01** |

Per run (SN: seeds 0, 1, 2; then no SN), AUROC vs Fashion-MNIST with GDA density / softmax entropy:
`dmnist_sn_seed0` 99.94 / 81.45, `dmnist_sn_seed1` 99.89 / 76.11, `dmnist_sn_seed2` 99.87 / 84.59,
`dmnist_nosn_seed0` 99.89 / 74.36, `dmnist_nosn_seed1` 99.87 / 79.55, `dmnist_nosn_seed2`
99.88 / 78.85. No run needed covariance jitter.

![Dirty-MNIST histograms](figures/dirty_mnist.png)

**Claim 3, two kinds of uncertainty: reproduced.** Softmax entropy separates ambiguous digits from
clean ones (96.8) but only partly separates ambiguous digits from clothes (74–78): it cannot tell
"ambiguous" from "unfamiliar". Feature density does the opposite: it separates ambiguous digits from
Fashion-MNIST almost perfectly (99.9) and clean from ambiguous digits only weakly (68–70, where 50
is chance). Across Ambiguous-MNIST test images, entropy follows how much the image's 10 sampled
labels disagree (Spearman ρ = 0.68 in every run) and density does not (ρ between −0.06 and −0.03).
The histograms show the same thing as the paper's Figure 2. The headline number matches: density
AUROC 99.90 ± 0.03 against the paper's 99.91; softmax entropy 80.72 ± 4.29 against 83.01, within
one standard deviation.

**SN on Dirty-MNIST: no difference again.** With density, SN minus no SN, paired by seed, is
+0.05, +0.02 and −0.01 AUROC points vs Fashion-MNIST; the ResNet-18 without SN separates the two
kinds of uncertainty just as well. The paper's contrast here is with LeNet and VGG-16 without SN,
which have no residual connections. On CIFAR-10 I checked whether ResNet-18's residual connections
explain this and found they do not (see the follow-up above); I did not repeat that on Dirty-MNIST.

**Accuracy and calibration.** Dirty-MNIST test accuracy is 83.5% because the Ambiguous-MNIST labels
are sampled and disagree, so no model can get them all right; on clean MNIST test the models reach
99.5%. Training accuracy levels off near 91% for the same reason. My ECE (before temperature
scaling, 1.50 with SN) is lower than the paper's 2.34; I did not look into the difference.

![Dirty-MNIST training curves](figures/dirty_mnist_training.png)

## 4. Discussion

**What reproduced.** The core mechanism works: a Gaussian density fitted after training on the
penultimate features of an ordinary softmax network flags OOD inputs better than softmax entropy,
on both a far (SVHN) and a near (CIFAR-100) OOD set, at the cost of one pass over the training
set and no change to training. Claim 3 reproduced fully, with numbers matching the paper's: softmax
entropy measures aleatoric uncertainty (ambiguous inputs) and feature density measures epistemic
uncertainty (unfamiliar inputs), so the two scores complement each other.

**What did not.** In my setting DDU came close to the ensemble but did not match it, and spectral normalisation made
no measurable difference, on CIFAR-10 or on Dirty-MNIST. Possible reasons, none of them settled:

- **Architecture.** The paper's main results use WideResNet-28-10. A ResNet-18 with residual
  connections may already be "sensitive" enough (distances in the input stay distances in the
  features) that adding SN's smoothness changes little. The paper's own Dirty-MNIST contrast uses
  different architectures (LeNet, VGG-16), not the same ResNet with and without SN; with the same
  ResNet-18, my no-SN models did as well as the SN ones. I tested the
  residual-connection part of this: without them SN still makes no difference (section 3).
- **SN is rarely active.** With coefficient 3 and residual connections, almost no layer reaches the
  limit by the end of training (section 3). A smaller coefficient would constrain the network more; I did not try one.
- **The "-mod" changes in both CIFAR-10 arms.** Leaky ReLU and average-pool shortcuts are part of the
  official CIFAR-10 recipe and I used them in both arms there. They may already prevent much of the feature
  collapse that SN is meant to prevent.
- **Few seeds.** Three seeds cannot resolve differences below about 1–2 points on SVHN, where one
  seed (seed 2) moves both arms by about 3 points.
- **Smaller density gain.** The density-over-softmax gain on SVHN is much smaller than in the paper,
  which is why DDU falls short of the ensemble. Whether that is due to ResNet-18 I cannot tell
  without also training WideResNet-28-10, which was beyond my compute budget: about 9× the
  compute of ResNet-18 per image, so by my estimate 15–20 h per run on a T4 and 100+ GPU hours for
  six runs, against the ~30 GPU hours a week Kaggle gives for free. Dirty-MNIST, where the paper
  also uses ResNet-18, is the one experiment where I used the paper's own model, and there my
  numbers match.

**Next steps**, in order of cost: two more seeds per CIFAR-10 arm (about 9 GPU hours; 5 seeds and a
5-member ensemble like the paper's); SN with a coefficient below 3, so that it actually constrains
the network (about 7 GPU hours for three seeds); WideResNet-28-10 runs (100+ GPU hours).

**What was easy.** The official code is clear and complete for CIFAR-10, the hyperparameters can be
read from it, and the density step is fast (seconds on a laptop).

**What was hard or missing from the paper.**

- The paper's Table 1 ECE is after temperature scaling, and the tuning of the temperature is not
  described; my first ECE looked three times worse until I found this.
- The official README and paper v3 give different DDU AUROCs on SVHN (98.09 ± 0.10 vs
  97.86 ± 0.19). I compare with the paper.
- Batch size and weight decay are not in the paper; I took them from the code.
- The official Dirty-MNIST command does not run as written (`--dataset dirty-mnist` vs the
  accepted `dirty_mnist`) and would train for 350 epochs instead of the paper's 50. The released
  Ambiguous-MNIST has 6,000 test images × 10 labels, not the 10k test images the paper describes.
- Spectral normalisation of convolutions depends on the input size, which is easy to get wrong
  (I found and fixed a rounding error for 28×28 MNIST, 7 → 3 instead of 4 pixels after a stride of 2, before any Dirty-MNIST run).
- Practical: one Kaggle version trained the wrong configuration under the right name; `train.py`
  now refuses a run whose folder name contradicts its settings. All problems I hit are logged in
  the [README](../README.md#problems--fixes-log).

## 5. Communication with the original authors

I did not contact the authors.
