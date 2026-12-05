# [Reproducibility] Deep Deterministic Uncertainty

> Template. Every section below is for you to write from your own results.
> Don't paste numbers into this file by hand: copy them from `scripts/summarise.py` output.

## 1. Scope of reproducibility
Which claims you tested (Claims 1–3), stated in your own words, and which you did not.

## 2. Methodology
- Code: written independently / adapted from the official code (say which parts)
- Models, datasets, training procedure
- Evaluation: OOD AUROC, accuracy, ECE; number of seeds

### Deviations from the paper

| What | Paper | This study | Why | Likely effect |
|---|---|---|---|---|
| Architecture | WideResNet-28-10 | ResNet-18 | compute | |
| Spectral norm | | | | |
| Ensemble size | 5 | 3 | compute | |
| Hyperparameters | | | | |

### Compute
GPU type, hours per run, total GPU hours.

## 3. Results
One table per claim: paper's number, your mean ± std, and whether it reproduced.

## 4. Discussion
What reproduced, what didn't, and your best explanation of each difference.
What was easy, what was hard, and what was missing from the paper.

## 5. Communication with the original authors
If you contacted them, what you asked and what they said.
