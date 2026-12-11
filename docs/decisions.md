# Decision log

One entry per decision taken in a sync or a PR discussion. Newest first.
Format: date, decision, why, who was there.

---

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
