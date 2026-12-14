#!/usr/bin/env bash
# Kaggle GPU pipeline, run from the repo root by the kernel built with scripts/kaggle/build_kernel.py.
#
#   bash scripts/kaggle/pipeline.sh train   # stage 1: split, stats, EDA, train all models, evaluate on val
#   bash scripts/kaggle/pipeline.sh final   # stage 2: E5 ablations, then open test + CCPD-Green ONCE
#
# Stage 1 builds the frozen split CSVs and the normalization stats (week-1 steps); they are
# committed to git after the run. Stage 2 never rebuilds them: it uses the committed ones or,
# if the shipped commit predates them, the copies in stage 1's outputs.zip (kernel source).
#
# Everything heavy (images, crop cache) lives under $WORK (default /tmp), outside
# /kaggle/working, so the saved output is only outputs.zip + pipeline.log.
set -euo pipefail

STAGE=${1:?usage: pipeline.sh train|final}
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

elif [ "$STAGE" = "final" ]; then
  step "restore stage-1 weights, runs and validation results"
  prev=$(find /kaggle/input -name outputs.zip | head -n 1)
  [ -n "$prev" ] || { echo "stage-1 outputs.zip not attached"; exit 1; }
  unzip -qo "$prev" 'weights/*' 'runs/*' 'reports/*' -d "$REPO"
  if [ ! -f data/splits/test.csv ]; then
    # Not committed yet: take the frozen CSVs and the train-only stats exactly as stage 1 wrote them.
    echo "split CSVs not in this commit: restoring them and config.yaml from stage 1"
    unzip -qo "$prev" 'data/splits/*' config.yaml -d "$REPO"
  fi
  ls weights data/splits
  grep -A3 '^preprocess:' config.yaml

  step "E5 ablations (validation only; separate weights, main models untouched)"
  python -m src.train.train_crnn --set augment.enabled=false crnn.weights_name=crnn_noaug.pt
  python -m src.train.train_crnn --set crnn.head=multihead crnn.weights_name=crnn_7head.pt
  python -m src.train.train_crnn --set crnn.use_lstm=false crnn.weights_name=crnn_convonly.pt
  python -m src.train.train_svm --set svm.pca_variance=null svm.weights_name=hog_svm_nopca.joblib
  python -m src.eval.ablations

  step "TEST SET, opened once (models and thresholds frozen in stage 1)"
  python -m src.eval.evaluate --split test --open-test-set
  python -m src.eval.figures --split test

  step "CCPD-Green out-of-distribution (E9)"
  python -m src.eval.evaluate --split ood --open-test-set
  python -m src.eval.figures --split ood
else
  echo "unknown stage $STAGE"; exit 2
fi

step "done"
