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
