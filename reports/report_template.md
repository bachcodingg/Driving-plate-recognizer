# License plate recognition for a parking gate: CRNN vs HOG + SVM

Group ID: ___ · Members: Bach, ___, ___, ___ · HDD5040, Topic F

> Each member writes the section for their own part (see roles in `docs/project_plan.md`).
> Check the section list against the brief before submission.

## 1. Introduction and product framing  *(Member 4)*

- Parking gate: wrong reads cost money or block drivers, so the system must know when to hand a plate to a human.
- Research question: how much does a segmentation-free recognizer (CRNN) gain over a segmentation-based one (HOG + SVM), under which capture conditions, and at what cost in latency and model size?

### Targets (fixed in week 1)

| Target | Value | Measured on | Met? (CRNN / SVM) |
|---|---|---|---|
| Full-plate accuracy on accepted plates | >= 98% | all 6 test subsets | |
| Coverage | >= 85% | all 6 test subsets | |
| Full-plate accuracy, no rejection | reported | per test subset | |
| End-to-end CPU latency, batch 1 | p95 < 100 ms | laptop CPU | |
| Total model size | < 20 MB | LocNet + recognizer | |

Source: `reports/results/test/targets.json`.

## 2. Related work  *(all)*

## 3. Dataset and EDA  *(Member 2)*

- CCPD2019, official partitions; subsample sizes; CCPD-Green OOD set.
- Figures: `reports/figures/eda/` (counts, characters per position, provinces, histograms, sample grids).
- Province imbalance (Anhui / Hefei) and how it is controlled (accuracy with and without slot 1).

## 4. Preprocessing and augmentation  *(Member 2)*

- File-name parsing, warp to 160 x 48, train-only normalization statistics.
- Augmentation mapped to the test subsets (DB, Blur, Rotate/Tilt, corner jitter); no flips.
- Known gap: validation comes from CCPD-Base.

## 5. Methodology  *(Bach, Member 3)*

- System diagram: LocNet / HSV baseline -> warp -> Model A or Model B.
- LocNet architecture; HSV baseline.
- Model A: CRNN, CTC, grammar-constrained beam search, confidence.
- Model B: segmentation (fallback rate), HOG, three SVMs, margin confidence.
- Why the comparison is fair.

## 6. Experimental setup  *(Member 4)*

- Frozen split, train-only fitting, model selection on val only, test opened once (week 5).
- Metrics (localization, recognition, practical, statistics, product).
- Hyperparameters (`config.yaml`), hardware, training time.

## 7. Results  *(Member 4)*

- E1 localization table. E2/E3 main table: model x subset with 95% CI (`reports/figures/results_table.md`).
- McNemar per subset (`mcnemar.csv`). Confusion matrices. Coverage curves with targets.
- E5 ablations (val). E8 greedy vs beam. E9 CCPD-Green. Speed and size.
- Loss curves, SVM grid heatmaps.

## 8. Discussion  *(all)*

- Validation-to-test gap per model (E4) and why.
- Segmentation dependency of Model B (fallback rate, E6 causes).
- Data bias: Hefei, province imbalance, CCPD-Green failures and whether rejection catches them.
- Privacy: plates are personal data under GDPR when linked to an owner; keep only plate string + timestamp, delete images after reading, set a retention period.
- Dataset terms: CCPD licence.

## 9. Conclusion and limitations  *(Bach)*

## 10. AI usage declaration  *(Member 4, from `docs/ai_usage_log.md`)*

## Appendix: team contributions and PR history
