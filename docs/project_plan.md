# Project plan: License plate recognition (HDD5040, Topic F)

Condensed from the team's project plan document. The plan is the reference; if code and plan disagree, record the decision in `docs/decisions.md`.

## Product framing

The system is the plate reader of an automated parking gate. A wrong read either lets a car leave without paying or blocks a paying driver, so the system must also know when to hand a plate to a human (accept vs. send to review).

**Research question:** how much does a segmentation-free recognizer (CRNN) gain over a segmentation-based one (HOG + SVM), under which capture conditions, and at what cost in latency and model size?

## Targets (fixed in week 1, revised only on validation results)

| Target | Value | Measured on |
|---|---|---|
| Full-plate accuracy on accepted plates | >= 98% | all 6 test subsets |
| Coverage (share of plates accepted) | >= 85% | all 6 test subsets |
| Full-plate accuracy with no rejection | reported, no target | per test subset |
| End-to-end CPU latency, batch 1 | p95 < 100 ms | laptop CPU |
| Total model size | < 20 MB | LocNet + recognizer |

## Architecture

```
image ──► LocNet (or HSV baseline) ──► 4 corners ──► perspective warp 160x48
                                                         │
                                   ┌─────────────────────┴─────────────────────┐
                                   ▼                                           ▼
                        Model A: CRNN + CTC                     Model B: segmentation + HOG + 3 SVMs
                   grammar-constrained beam search                  plate-grammar classifiers
                                   │                                           │
                                   └──────► plate string + confidence ◄────────┘
                                                 accept / review
```

Localization and warping are shared, so any accuracy gap between A and B comes from the recognizer alone.

## Data

CCPD2019 with official splits. Train: 40,000 images from the official train list (seed 42). Val: 8,000 from the official val list. Test: 2,000 from each of DB, Blur, FN, Rotate, Tilt, Challenge (12,000). OOD: 500 CCPD-Green plates (8 characters), used once in week 5.

All fitted parameters (mean/std, StandardScaler, PCA) are fitted on train only. Augmentation is train only and targets the capture conditions named by the test subsets. No horizontal flips.

## Experiments

- **E1** Localization: LocNet vs HSV baseline, per test subset.
- **E2** Recognition on ground-truth crops: CRNN vs HOG-SVM (main comparison).
- **E3** End-to-end: LocNet crops into both recognizers.
- **E4** Robustness: E2/E3 per subset, plus validation-to-test gap.
- **E5** Ablations (val only): augmentation on/off; CTC vs 7-head; BiLSTM vs conv-only; HOG with/without PCA.
- **E6** Error analysis: 30 failures per model grouped by cause.
- **E7** Confidence and rejection: accuracy vs coverage, threshold chosen on val.
- **E8** Decoding: greedy vs grammar-constrained beam search.
- **E9** Out of distribution: CCPD-Green.

## Team roles

The group turned out to have one member, Bach, who holds all four roles (decision of 2026-12-16 in `docs/decisions.md`). The table is the original plan.

| Role | Owner | Builds | Reviews |
|---|---|---|---|
| Model development | Bach | LocNet, grammar-constrained decoding, confidence scores, repo and CI | CRNN training, HOG-SVM |
| Data and preprocessing | Member 2 | Download, parser, split CSVs, warping, augmentation, EDA; trains CRNN in week 3 | LocNet |
| Traditional model, system and GUI | Member 3 | Segmentation, HOG-SVM, Streamlit app, demo video | Evaluation script |
| Experiments and report | Member 4 | Evaluation script, statistics, coverage curves, figures, report, AI-usage log | Segmentation |

## Timeline

| Week | Done when |
|---|---|
| 1 | Split CSVs frozen; targets written down |
| 2 | LocNet val IoU > 0.7 on most plates |
| 3 | Both recognizers output strings and confidence on val |
| 4 | GUI runs end-to-end; threshold frozen |
| 5 | Test set opened exactly once |
| 6 | `GroupID_ProjectName.zip` submitted |

## Scope (drop from the right if time is short)

| Must | Should | Could |
|---|---|---|
| LocNet, CRNN-CTC, HOG-SVM | Confidence scores and rejection (E7) | E5 ablations |
| Frozen split, E1-E4, E6 | Grammar-constrained decoding (E8) | HSV localization baseline |
| Streamlit GUI with all 4 functions | CCPD-Green test (E9) | Docker image |
| Report with all 10 sections, demo video | Targets table checked in the report | CI beyond unit tests |

## Open questions

- Submission deadline and group ID.
- ~~Names of members 2 to 4.~~ Single-member group.
- Whether the instructor accepts CCPD's official partition instead of 70/15/15.
