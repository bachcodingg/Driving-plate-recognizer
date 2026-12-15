# Decision log

One entry per decision taken in a sync or a PR discussion. Newest first.
Format: date, decision, why, who was there.

---

## 2026-12-16: The group has one member

- **Decision:** Bach holds all four roles. The report lists one author and replaces the role table with a short contributions note. The demo video keeps the plan's storyline (problem, easy plate, hard plate, review, CCPD-Green, results) with one narrator.
- **Why:** The plan was written for four members. Its builder/reviewer pairs and its rule that "at least two team members speak" in the video cannot apply to one person. Unit tests, CI and this log stand in for the cross-review.

## 2026-12-15: LocNet is retrained over the whole cosine schedule; the better of the two on val is kept

- **Decision:** In stage `final`, LocNet is trained again with `locnet.patience=30` (the full 30-epoch cosine schedule, best val-IoU epoch kept). The stage-1 model is kept as `weights/locnet_es.pt`, the new one as `weights/locnet_full.pt`, and whichever has the higher validation IoU becomes `weights/locnet.pt`. Validation is then re-evaluated and the thresholds re-frozen before the test set is opened. Training images are now decoded at half size and photometric augmentation runs after the resize to 256 x 416; validation and inference are unchanged.
- **Why:** Stage 1 stopped at epoch 10 (patience 5) while the learning rate was still ~75% of its peak, and val IoU was still swinging between 0.60 and 0.85 from epoch to epoch. Localization causes most of the CRNN's end-to-end errors (val 99.8% on ground-truth crops vs 98.5% on LocNet crops; 17 of 30 inspected failures). The full schedule was too slow before: augmenting the 720 x 1160 image took ~80 ms per sample (14 min per epoch); the new order takes ~7 ms with the same corner targets (`tests/test_dataset.py`). The choice between the two models uses validation only.

## 2026-12-15: Model B segments with the plate template fitted to the projection profile

- **Decision:** `src/models/segment.py` now fits the standard plate layout (7 x 45 mm characters, 12 mm gaps, 34 mm after the second character) to the vertical projection profile: a global shift and scale that put the most ink in the character slots and the least in the gaps, then +-2 px per slot. The first, merge/split version stays available as `svm.segmentation=projection` and its model is kept as `weights/hog_svm_projection.joblib` for the E5 table. Model B is retrained (stage `svm`) and the val thresholds are re-frozen. The test set was not opened.
- **Why:** On validation the first version reached 7 boxes on 98.75% of plates but put them in the wrong place on many: at positions 3-7 the SVM output equalled the *neighbouring* ground-truth character 10-24% of the time, alphanumeric character accuracy was 77.5% and full-plate accuracy 55.6% (CRNN: 99.8%). At 160 x 48 px characters are ~16 px wide with ~4 px gaps, so after Otsu they touch; the merge step then joins a narrow "1" with its neighbour and every later character shifts. The plan requires a fair segmenter, not a strawman, and model choices may use validation results.

## 2026-12-15: Accept/review thresholds stay as chosen on val, even though the CRNN's accepts everything

- **Decision:** Keep the E7 rule (lowest threshold whose accepted accuracy on val LocNet crops reaches 98%). For the CRNN this accepts every val plate (98.5% plate accuracy already), so on test it will accept everything too.
- **Why:** Changing the rule after seeing that would be an ad-hoc choice; the plan fixed it in week 1. The report shows the val coverage curve and discusses that validation (CCPD-Base) is easier than test, which is exactly the gap E4 measures.

## 2026-12-14: Train on Kaggle, data from a checksummed Hugging Face mirror

- **Decision:** All training and evaluation runs on a Kaggle T4 in two stages (`scripts/kaggle/pipeline.sh train`, then `final`). CCPD2019 and CCPD2020 are downloaded inside the Kaggle session from Hugging Face mirrors and checked against their SHA-256.
- **Why:** The official Google Drive link refuses automated downloads ("too many users"). The CCPD2019 archive is byte-identical (13,164,924,944 bytes, SHA-256 `e4fd23c9…cb44e`) in two independent mirrors. The laptop (4 GB GPU, 16 GB RAM) ran out of memory during the local download and the CUDA install.

## 2026-12-14: Ablations and the test run happen in stage 2, after the validation results are checked

- **Decision:** Stage 1 trains the three models and freezes the thresholds on val. Stage 2 runs the E5 ablations (validation only, published under other weight names) and then opens test and CCPD-Green once.
- **Why:** The main models must be frozen and their validation results reviewed before the test set is opened. Ablations never touch `weights/crnn.pt`, `weights/hog_svm.joblib` or the thresholds.

## 2026-12-14: Figures are written per split and from the published runs only

- **Decision:** `src.eval.figures` writes to `reports/figures/<split>/`, and loss curves / SVM heatmaps come from the latest run whose weights were published under the main name.
- **Why:** Otherwise the test figures overwrite the validation figures, and the newest ablation run (conv-only CRNN, no-PCA SVM) would be plotted instead of the evaluated model.

## 2026-12-11: Repo skeleton follows the project plan layout

- **Decision:** Code lives in `src/` (data, models, train, eval), GUI in `app/`, tests in `tests/`. All scripts run as modules from the repo root (`python -m src.train.train_loc`).
- **Why:** Kaggle/Colab notebooks stay thin and import from `src/`; the same code path runs locally, in CI and in Docker.

## 2026-12-11: Official CCPD partitions instead of 70/15/15

- **Decision:** Use CCPD2019 `splits/train.txt` and `splits/val.txt` for train/val, and the six challenge subsets as test. Subsample once with seed 42 and commit the CSVs.
- **Why:** The brief says official partitions take precedence. Still to confirm with the instructor by email (open question).

## 2026-12-11: Targets fixed before any training

- **Decision:** accepted accuracy >= 98%, coverage >= 85%, p95 CPU latency < 100 ms, total size < 20 MB. Stored in `config.yaml` under `eval.targets`.
- **Why:** Targets may only be revised using validation results, never test results.

## 2026-12-11: HOG written in NumPy

- **Decision:** Model B's HOG features are implemented in `src/models/hog_svm.py` (unsigned gradients, 9 bins, 5x5 cells, 2x2 blocks, L2-Hys) instead of calling `cv2.HOGDescriptor` or scikit-image.
- **Why:** OpenCV 5 no longer ships `HOGDescriptor` in the main package, and a hand-written extractor is easier to explain in the report. A 40 x 20 character gives 756 features.

## 2026-12-11: CRNN early stopping breaks ties with validation loss

- **Decision:** The CRNN monitors (val plate accuracy, -val loss) lexicographically.
- **Why:** CTC sits at 0% plate accuracy for the first epochs while the loss still falls. Monitoring accuracy alone would stop training during that plateau.

## 2026-12-11: Accept/review threshold chosen on LocNet crops

- **Decision:** E7 thresholds are chosen on validation using end-to-end (LocNet) crops, because that is what the deployed gate sees. They are frozen in `weights/thresholds.json` and only applied to test.
- **Why:** Choosing them on ground-truth crops would overstate coverage at deployment.
