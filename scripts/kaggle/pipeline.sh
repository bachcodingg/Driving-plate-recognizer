#!/usr/bin/env bash
# Kaggle GPU pipeline, run from the repo root by the kernel built with scripts/kaggle/build_kernel.py.
#
#   bash scripts/kaggle/pipeline.sh train   # stage 1: split, stats, EDA, train all models, evaluate on val
#   bash scripts/kaggle/pipeline.sh svm     # stage 1b (CPU is enough): retrain Model B on top of stage 1,
#                                           # re-run the val evaluation (thresholds re-frozen on val)
#   bash scripts/kaggle/pipeline.sh final   # stage 2: E5 ablations, then open test + CCPD-Green ONCE
#
# Stage 1 builds the frozen split CSVs and the normalization stats (week-1 steps); they are
# committed to git after the run. Stage 2 never rebuilds them: it uses the committed ones or,
# if the shipped commit predates them, the copies in stage 1's outputs.zip (kernel source).
#
# Everything heavy (images, crop cache) lives under $WORK (default /tmp), outside
# /kaggle/working, so the saved output is only outputs.zip + pipeline.log.
set -euo pipefail

STAGE=${1:?usage: pipeline.sh train|svm|final}
WORK=${WORK:-/tmp}
OUT=${OUT:-/kaggle/working}
REPO=$(pwd)
export PYTHONUNBUFFERED=1 TQDM_DISABLE=1 PYTHONIOENCODING=utf-8

step() { echo; echo "=== [$(date '+%H:%M:%S')] $*"; }

package() {
  local rc=$?
  step "packaging outputs (exit code $rc)"
  cd "$REPO"
  rm -f "$OUT/outputs.zip"
  zip -qr "$OUT/outputs.zip" weights runs reports config.yaml data/splits -x '*.gitkeep' || true
  ls -la "$OUT"
  exit $rc
}
trap package EXIT

restore_previous() {
  step "restore weights, runs and validation results of the previous stage"
  prev=$(find /kaggle/input -name outputs.zip | head -n 1)
  [ -n "$prev" ] || { echo "previous stage's outputs.zip not attached"; exit 1; }
  echo "from $prev"
  unzip -qo "$prev" 'weights/*' 'runs/*' 'reports/*' -d "$REPO"
  # archives made before country profiles hold the files directly in weights/
  mkdir -p weights/cn && find weights -maxdepth 1 -type f ! -name .gitkeep -exec mv -t weights/cn {} +
  # The frozen split CSVs and the train-only normalization stats are committed after stage 1.
  [ -f data/splits/test.csv ] || { echo "frozen split CSVs missing from this commit"; exit 1; }
  grep -q 'mean: \[0.45, 0.45, 0.45\]' config.yaml && { echo "normalization stats missing from config.yaml"; exit 1; }
  ls weights/cn data/splits
  grep -A4 '^preprocess:' config.yaml
}

step "environment"
nvidia-smi || true
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
nproc; free -g; df -h "$WORK" "$OUT"
git log -1 --oneline

step "python dependencies (keep Kaggle's CUDA torch and its OpenCV)"
skip='^(torch|streamlit)'
python -c "import cv2" 2>/dev/null && skip='^(torch|streamlit|opencv)'
pip install -q $(grep -v -E "$skip" requirements.txt)

step "font for Chinese characters"
python scripts/download_font.py

step "dataset"
mkdir -p "$WORK/cache"
ln -sfn "$WORK/cache" data/cache
bash scripts/kaggle/fetch_ccpd.sh "$WORK/ccpd"

if [ "$STAGE" = "train" ]; then
  step "freeze split CSVs (seed 42)"
  python -m src.data.split
  wc -l data/splits/*.csv

  step "normalization mean/std on train only"
  python -m src.data.normstats

  step "EDA figures"
  python -m src.data.eda

  step "warped-crop cache"
  python -m src.train.cache --splits train val

  step "LocNet"
  python -m src.train.train_loc

  step "CRNN-CTC (Model A)"
  python -m src.train.train_crnn

  step "HOG-SVM (Model B)"
  python -m src.train.train_svm

  step "validation evaluation: E1-E4, E6-E8; freezes accept/review thresholds"
  python -m src.eval.evaluate --split val
  python -m src.eval.figures --split val

elif [ "$STAGE" = "svm" ]; then
  restore_previous
  step "keep the first Model B (projection segmentation) for the E5 table"
  [ -f weights/cn/hog_svm_projection.joblib ] || cp weights/cn/hog_svm.joblib weights/cn/hog_svm_projection.joblib

  step "HOG-SVM (Model B) with template segmentation"
  python -m src.train.train_svm

  step "validation evaluation again: Model B changed, thresholds re-frozen on val"
  python -m src.eval.evaluate --split val
  python -m src.eval.figures --split val

elif [ "$STAGE" = "final" ]; then
  restore_previous

  step "warped-crop cache (the CRNN ablations train from it)"
  python -m src.train.cache --splits train val

  step "LocNet again, whole cosine schedule (stage 1 early-stopped at epoch 10)"
  [ -f weights/cn/locnet_es.pt ] || cp weights/cn/locnet.pt weights/cn/locnet_es.pt
  python -m src.train.train_loc --set locnet.weights_name=locnet_full.pt

  step "keep the LocNet with the higher validation IoU"
  python - <<'PY'
import shutil, torch
best = {n: torch.load(f"weights/cn/{n}", map_location="cpu", weights_only=False)["val"]["iou"]
        for n in ("locnet_es.pt", "locnet_full.pt")}
pick = max(best, key=best.get)
print({k: round(v, 4) for k, v in best.items()}, "->", pick)
shutil.copy2(f"weights/cn/{pick}", "weights/cn/locnet.pt")
PY

  step "validation evaluation again: LocNet may have changed, thresholds re-frozen on val"
  python -m src.eval.evaluate --split val
  python -m src.eval.figures --split val

  step "E5 ablations (validation only; separate weights, main models untouched)"
  python -m src.train.train_crnn --set augment.enabled=false crnn.weights_name=crnn_noaug.pt
  python -m src.train.train_crnn --set crnn.head=multihead crnn.weights_name=crnn_7head.pt
  python -m src.train.train_crnn --set crnn.use_lstm=false crnn.weights_name=crnn_convonly.pt
  python -m src.train.train_svm --set svm.pca_variance=null svm.weights_name=hog_svm_nopca.joblib
  python -m src.eval.ablations

  step "TEST SET, opened once (models and thresholds frozen on val above)"
  python -m src.eval.evaluate --split test --open-test-set
  python -m src.eval.figures --split test

  step "CCPD-Green out-of-distribution (E9)"
  python -m src.eval.evaluate --split ood --open-test-set
  python -m src.eval.figures --split ood
else
  echo "unknown stage $STAGE"; exit 2
fi

step "done"
