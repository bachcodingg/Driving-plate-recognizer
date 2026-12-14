# Training on Kaggle

The whole pipeline runs on a Kaggle GPU in two stages. Nothing is downloaded to your laptop except the
results (`outputs.zip`, a few tens of MB).

| Stage | Runs | Time (T4) |
|---|---|---|
| 1 `train` | download CCPD (Hugging Face mirror, checksummed), freeze the split CSVs, normalization stats, EDA, crop cache, LocNet, CRNN, HOG-SVM, validation evaluation (freezes the accept/review thresholds), validation figures | about 5 to 7 h |
| 2 `final` | E5 ablations (validation only), then the **one-time** test run and the CCPD-Green run, test and OOD figures | about 4 to 6 h |

Between the stages: check the validation results, then commit `data/splits/*.csv` and the
normalization stats in `config.yaml` from stage 1's `outputs.zip`. Stage 2 clones that commit.

## Requirements

- A Kaggle account with a verified phone number (needed for GPU and internet access).
- The Kaggle CLI (`pip install kaggle`) logged in: `kaggle auth login`, or an API token saved as
  `%USERPROFILE%\.kaggle\kaggle.json` (Linux/macOS: `~/.kaggle/kaggle.json`).

## Push and follow a stage

```bash
python scripts/kaggle/build_kernel.py --stage train --user <kaggle-user>      # ships HEAD as a git bundle
kaggle kernels push -p build/kaggle-train --accelerator NvidiaTeslaT4         # P100 is retired and too old for current PyTorch
kaggle kernels status <kaggle-user>/plate-recognizer-train
kaggle kernels output <kaggle-user>/plate-recognizer-train -p build/kaggle-train/out
```

The kernel runs exactly the commit it was built from, so nothing has to be pushed to GitHub first
(`--clone` makes it clone from GitHub instead). Stage 2 is the same with `--stage final`; the builder
adds the stage-1 kernel as a kernel source so its `outputs.zip` is available.

Unzip `outputs.zip` at the repo root: it holds `weights/`, `runs/`, `reports/`, `config.yaml` and `data/splits/`.
