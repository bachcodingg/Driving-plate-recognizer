#!/usr/bin/env bash
# Download CCPD2019 and CCPD2020 (green plates) into $1 and link them to data/CCPD2019, data/CCPD2020.
#
#   bash scripts/kaggle/fetch_ccpd.sh /tmp/ccpd
#
# The official Google Drive links often refuse automated downloads ("too many users"), so this
# uses Hugging Face mirrors. The CCPD2019 archive is byte-identical in two independent mirrors
# (htkien95/ccpd2019 and JorgeLlorente/CCPD-Dataset); every archive is checked against its SHA-256.
set -euo pipefail

DEST=${1:-/tmp/ccpd}
REPO=$(pwd)
mkdir -p "$DEST"

fetch() {  # url, file, sha256
  local url=$1 out=$DEST/$2 sha=$3
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    if curl -fsSL --retry 10 --retry-delay 5 --retry-all-errors -C - -o "$out" "$url"; then break; fi
    echo "download of $2 interrupted (attempt $attempt), resuming"; sleep 10
  done
  echo "$sha  $out" | sha256sum -c -
}

if [ ! -d "$DEST/ccpd2019_extracted" ]; then
  fetch https://huggingface.co/datasets/htkien95/ccpd2019/resolve/main/CCPD2019.tar.xz CCPD2019.tar.xz \
        e4fd23c9f289c9e5404d9b25da6b2453714150c71b8804c7e96b9d94debcb44e
  mkdir -p "$DEST/ccpd2019_extracted"
  tar -xJf "$DEST/CCPD2019.tar.xz" -C "$DEST/ccpd2019_extracted"
  rm -f "$DEST/CCPD2019.tar.xz"
fi

if [ ! -d "$DEST/ccpd2020_extracted" ]; then
  fetch https://huggingface.co/datasets/htkien95/ccpd2020/resolve/main/CCPD2020.zip CCPD2020.zip \
        7ce77266d2fa216e1903df47be800b25fa1f408b985920dbb5e15bc6cfd72271
  mkdir -p "$DEST/ccpd2020_extracted"
  unzip -q "$DEST/CCPD2020.zip" -d "$DEST/ccpd2020_extracted"
  rm -f "$DEST/CCPD2020.zip"
fi

# The archives' top-level folder names are not guaranteed: find the folders by their content.
base=$(find "$DEST/ccpd2019_extracted" -maxdepth 3 -type d -name ccpd_base | head -n 1)
green=$(find "$DEST/ccpd2020_extracted" -maxdepth 3 -type d -name ccpd_green | head -n 1)
[ -n "$base" ] || { echo "ccpd_base/ not found in the CCPD2019 archive"; exit 1; }
[ -n "$green" ] || { echo "ccpd_green/ not found in the CCPD2020 archive"; exit 1; }
[ -d "$(dirname "$base")/splits" ] || { echo "splits/ not found next to ccpd_base/"; exit 1; }

ln -sfn "$(dirname "$base")" "$REPO/data/CCPD2019"
ln -sfn "$(dirname "$green")" "$REPO/data/CCPD2020"
echo "CCPD2019 -> $(dirname "$base"):"; ls "$REPO/data/CCPD2019/"; ls "$REPO/data/CCPD2019/splits/"
echo "CCPD2020 -> $(dirname "$green"):"; ls "$REPO/data/CCPD2020/ccpd_green/"
