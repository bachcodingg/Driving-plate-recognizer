# Driving plate recognizer

License plate recognition for an automated parking gate (HDD5040, Topic F).
A shared localizer finds the plate and warps it to 160 x 48 px; two interchangeable recognizers read it:

- **Model A, deep learning:** custom CRNN (CNN + BiLSTM) trained with CTC, decoded with a grammar-constrained beam search.
- **Model B, traditional:** projection-profile segmentation + hand-written HOG features + three SVMs (province / letter / alphanumeric).

Both output the same 7-character string and a confidence, so the gate can **accept** a read or **send it to review**.
Every network layer is written in this repo. There are no `torchvision.models` and no pretrained weights.

```
image ─► LocNet (or HSV baseline) ─► 4 corners ─► warp 160x48 ─┬─► CRNN + CTC ──────────┬─► plate + confidence ─► accept / review
                                                               └─► segment + HOG + SVM ─┘
```

The full plan (targets, experiments E1 to E9, roles, timeline) is in [`docs/project_plan.md`](docs/project_plan.md).

## Repository layout

```
config.yaml            paths, seeds, hyperparameters, targets (single source of truth)
Makefile               make split / train-loc / train-crnn / train-svm / eval-val / eval-test / app ...
data/splits/           frozen train.csv val.csv test.csv ood.csv (committed; images are not)
src/countries/         one profile per country: characters, formats, sizes, colours, plate key (cn, de, vn, us)
src/data/              charset, ccpd_parser, split, warp, augment, dataset, eda, synthetic, plate_generator
src/models/            locnet, hsv_localizer, crnn, decode, segment, hog_svm
src/train/             train_loc, train_crnn, train_svm, cache
src/eval/              metrics, stats, evaluate (E1-E4, E6-E9), ablations (E5), figures
src/pipeline.py        end-to-end PlateReader used by evaluation and the GUI
app/app.py             Streamlit GUI
tests/                 unit tests + synthetic end-to-end smoke tests (run in CI)
notebooks/             thin Kaggle/Colab notebook that imports from src/
docs/                  project plan, decision log, AI usage log
reports/               report template, generated figures and result tables
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
make font            # Noto Sans SC, needed to draw Chinese province characters
make test            # unit tests + smoke tests on synthetic data (about 2 minutes on CPU)
```

`make smoke` runs split → train → evaluate on a tiny synthetic dataset, to check a new machine before spending GPU time.

## Dataset

[CCPD2019](https://github.com/detectRecog/CCPD) (one plate per 720 x 1160 image, all labels in the file name).
The archive is several GB and hosted on Google Drive / BaiduYun. One team member downloads it once to a shared drive or a Kaggle dataset.

1. Download `CCPD2019.tar.xz` and extract it to `data/CCPD2019/` (it must contain `ccpd_base/`, the six challenge folders and `splits/`).
2. For the out-of-distribution test (E9), download CCPD2020 (green plates) to `data/CCPD2020/` (must contain `ccpd_green/`).
3. **Week 1 only:** `make split` builds the frozen CSVs (seed 42). Train 40,000 and val 8,000 come from the official lists; test is 2,000 from each of DB, Blur, FN, Rotate, Tilt and Challenge; OOD is 500 green plates. Commit `data/splits/*.csv`. Never rebuild val or test after that.
4. `make stats` fits the normalization mean/std on train only. `make eda` writes the EDA figures.

Check CCPD's licence before putting any sample image in the repo, the GUI or the Docker image.

## Training

| Step | Command | Notes |
|---|---|---|
| Crop cache | `make cache` | warps ground-truth crops once, which makes CRNN training much faster |
| LocNet | `make train-loc` | Adam 1e-3, cosine schedule, 30 epochs, early stopping on val IoU |
| CRNN | `make train-crnn` | Adam 1e-3 one-cycle, 40 epochs, batch 128, AMP on GPU |
| HOG-SVM | `make train-svm` | grid C x gamma on val; `--linear` for a fast LinearSVC first try |
| Ablations (E5) | `make ablations` | no augmentation, 7-head, conv-only, no PCA; validation only |

Override any setting without editing the config, for example `python -m src.train.train_crnn --set crnn.lr=3e-4 crnn.epochs=20`.
Each run writes `runs/<name>-<timestamp>/` with its config, git hash, per-epoch log and best checkpoint. The best weights are copied to `weights/cn/`.
On Kaggle or Colab use [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb).

## Evaluation

```bash
make eval-val                  # E1-E4, E6-E8 on val; freezes the accept/review thresholds in weights/cn/thresholds.json
make figures                   # loss curves, results table, confusion matrices, coverage curves, qualitative grid
make eval-test                 # week 5, ONCE, after every model is frozen
make eval-ood                  # CCPD-Green (E9)
make figures SPLIT=test
```

The test run leaves `reports/results/test/OPENED.txt` and refuses a second run unless `--force-reopen` is passed. A forced re-run must be declared in the report.
Results (per-plate predictions, per-subset metrics with bootstrap CIs, McNemar tests, rejection, speed and the targets check) go to `reports/results/<split>/`.

| Target | Value |
|---|---|
| Full-plate accuracy on accepted plates | ≥ 98% |
| Coverage | ≥ 85% |
| End-to-end CPU latency, batch 1 | p95 < 100 ms |
| LocNet + recognizer size | < 20 MB |

## GUI

```bash
make samples     # copy 10 test images into app/samples (after downloading CCPD)
make app         # streamlit run app/app.py
```

The final trained models (`locnet.pt`, `crnn.pt`, `hog_svm.joblib`) and the frozen thresholds are committed in `weights/cn/`, so the app runs right after cloning without retraining. Since release 1.0.0-rc1, `locnet.pt` and `crnn.pt` there are the product models, fine-tuned on hard conditions and green plates (95.1% plate accuracy on the product holdout with release 1.0.0-rc2, see `reports/results/holdout/`). The models behind the course report and its test results are the ones in commit `9f8e043`.

The app is an operator console with four tabs. **Read plate** takes an upload, the camera or a sample. It shows a gate decision (open / accept / deny / review), using the sidebar allowlist and a site confidence threshold. **Batch** reads many images and exports CSV. **Event log** keeps the session's reads as text and exports CSV. **Model card** shows measured performance and known limits. The decision rules are in `src/gate.py`. The plan for turning the project into a product is in [`docs/product_plan.md`](docs/product_plan.md).

Upload an image or pick a sample. The app draws the predicted quadrilateral, shows the warped crop, and runs both recognizers. For each one it shows the string, the per-character confidence, the inference time and an **Accept** or **Send to review** badge. A sidebar toggle switches between LocNet and the classical HSV localizer. Images are processed in memory and never stored.

Other countries: the profiles for Germany, Vietnam and the USA are in place, but **only China has a trained release**. A first German reader, trained on drawn plates only, reads 131 of 138 real test plates completely right; see [`docs/germany.md`](docs/germany.md) for what that does and does not show. Training for new countries runs on Google Colab: [`docs/colab.md`](docs/colab.md). `PLATE_COUNTRY` selects the profile. Make synthetic training plates with:

```bash
python -m src.data.plate_generator --country de --n 1000 --out data/synthetic/de
```

Docker (CPU): follow [`docs/operations.md`](docs/operations.md) to create an API key and a console account, then open http://localhost:8501. Privacy templates are in [`docs/privacy.md`](docs/privacy.md), the plan for other countries in [`docs/expansion_plan.md`](docs/expansion_plan.md).

## Team workflow

- Work goes through pull requests with one reviewer. Each model has a builder and a reviewer from another role.
- Decisions are recorded in [`docs/decisions.md`](docs/decisions.md); AI tool use is logged as it happens in [`docs/ai_usage_log.md`](docs/ai_usage_log.md).
- CI (GitHub Actions) runs the tests on every push.
