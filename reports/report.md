---
title: "License plate recognition for a parking gate: CRNN vs HOG + SVM"
subtitle: "HDD5040 Foundations of AI, Topic F"
---

**Group ID:** TBD-GROUP · **Author:** Võ Gia Bách (single-member group)

## 1. Introduction and product framing

The system is the plate reader of an automated parking gate. A wrong read has a cost on both sides: it either lets a car leave without paying or blocks a paying driver at the barrier. The reader must therefore output a plate string and also say when it is unsure, so that a human operator can check the plate. Every read ends in one of two decisions: **accept** or **send to review**.

**Research question.** How much does a segmentation-free recognizer (a CRNN trained with CTC) gain over a segmentation-based one (character segmentation, HOG features and SVMs), under which capture conditions, and at what cost in latency and model size?

Both recognizers read the same perspective-warped plate crop produced by one shared localizer, so any accuracy gap between them comes from the recognition stage alone.

### Targets (fixed in week 1, before any training)

| Target | Value | Measured on | CRNN | HOG-SVM |
|---|---|---|---|---|
| Full-plate accuracy on accepted plates | ≥ 98% | all 6 test subsets | 72.9% ✗ | 58.4% ✗ |
| Coverage (share of plates accepted) | ≥ 85% | all 6 test subsets | 96.2% ✓ | 8.9% ✗ |
| Full-plate accuracy, no rejection | reported | all 6 test subsets | 70.3% | 20.8% |
| End-to-end CPU latency, batch 1 | p95 < 100 ms | laptop CPU | 133 ms ✗ | 352 ms ✗ |
| Total model size | < 20 MB | LocNet + recognizer | 14.9 MB ✓ | 35.6 MB ✗ |

Sources: `reports/results/test/targets.json` and `reports/results/latency_laptop.json`. The thresholds behind the first two rows were chosen on validation and frozen before the test set was opened. All accuracies are end to end (LocNet crops).

## 2. Related work

**Plate localization.** Classical pipelines find the plate from colour (blue/yellow masks in HSV), edge density or morphology and keep candidates with a plate-like aspect ratio. They are fast but break under low light, blur and strong perspective. CNN detectors replaced them: the CCPD authors' RPnet (Xu et al., ECCV 2018) regresses the plate box and reads the characters in one network. Our LocNet follows the simpler idea of regressing the four corners directly, which is possible because every CCPD image contains exactly one plate, and gives the perspective warp for free.

**Segmentation-based recognition.** The traditional route segments the plate into characters (connected components, projection profiles) and classifies each one with hand-crafted features. HOG (Dalal and Triggs, 2005) with an SVM is the standard pairing for character classification. Its weak point is the segmentation step: a merged or broken character makes the whole plate wrong, whatever the classifier does.

**Segmentation-free recognition.** The CRNN of Shi, Bai and Yao (2017) reads a text line as a sequence: a CNN turns the image into a sequence of column features, a bidirectional LSTM models context, and the network is trained with Connectionist Temporal Classification (CTC, Graves et al., 2006), which removes the need for character positions. LPRNet (Zherzdev and Gruzdev, 2018) showed that a small segmentation-free network reaches real-time plate recognition. Constrained decoding with a plate grammar is a known way to add domain knowledge at test time without retraining.

**Selective prediction.** Accepting a prediction only when the model is confident, and measuring accuracy against coverage, is the standard way to evaluate a classifier that may abstain (Geifman and El-Yaniv, 2017). It matches the parking-gate setting directly.

## 3. Dataset and EDA

**CCPD2019** (Chinese City Parking Dataset; Xu et al., 2018) contains about 290,000 images of 720 × 1160 px, each with exactly one blue plate, collected at parking lots in Hefei, Anhui. All labels are encoded in the file name: plate area ratio, tilt, bounding box, the four corners, the seven character indices, brightness and blur. We use the **official partitions**: `splits/train.txt` and `splits/val.txt` (both drawn from CCPD-Base) and the six challenge subsets as test. The brief allows official partitions instead of a 70/15/15 split.

The split was built once with seed 42 (`make split`) and committed as CSV files. Val and test were never rebuilt. Plates containing CCPD's "O" placeholder character were dropped.

| Split | Source | Size | Use |
|---|---|---|---|
| Train | official train list (CCPD-Base) | 40,000 | training all models |
| Val | official val list (CCPD-Base) | 8,000 | early stopping, hyperparameters, thresholds |
| Test | DB, Blur, FN, Rotate, Tilt, Challenge | 6 × 2,000 = 12,000 | final evaluation, opened once |
| OOD | CCPD-Green (2020), 8-character plates | 500 | E9, opened once |

- **One province dominates.** 皖 (Anhui) is the first character of 38,369 of the 40,000 training plates (95.9%); the next are 苏 (659), 浙 (253) and 沪 (135), and several provinces occur fewer than ten times. Province accuracy on CCPD is therefore mostly 皖 accuracy, so we also report accuracy without the province character.
- **Plates are small.** The median plate box is 246 × 91 px in a 720 × 1160 image in CCPD-Base, about 2.7% of the image. After the resize to the LocNet input the plate is roughly 140 × 20 px.
- **The test subsets differ in the way their names say.** Median brightness (CCPD's own label) is 113 in Base but 28 in DB. The far/near subset (FN) has the largest plates (median box 292 × 158 px), while Challenge has the smallest (175 × 82 px). The height of the bounding box relative to its width shows the perspective: box aspect ratio is 2.7 in Base, 1.2 in Rotate and 1.2 in Tilt.
- **Label fields.** The bounding box and the four corners use the same pixel convention everywhere. The area and tilt fields do not: in this release CCPD-Base file names start with a 14-digit field and give tilt around 90°, the challenge subsets give a 4-digit area and tilt around 0°. No model uses these two fields; the EDA statistics above use the box from the corners.
- **CCPD-Green (OOD)** plates have 8 characters (new-energy vehicles); all 500 OOD plates have length 8, which a 7-character reader cannot get fully right. E9 measures how both models fail on them.

Figures: `reports/figures/eda/`.

## 4. Preprocessing and augmentation

- **Parsing.** `src/data/ccpd_parser.py` turns each file name into bounding box, four ordered corners (TL, TR, BR, BL) and the plate string, using the index tables from the CCPD README. Unit tests cover the parser.
- **Localization input.** The full image is resized to 256 × 416 (H × W) and normalized with the per-channel mean and standard deviation fitted on 2,000 training images (`make stats`). Mean (0.4185, 0.4710, 0.4422), std (0.2877, 0.2797, 0.2946) (RGB).
- **Recognition input.** The plate is perspective-warped to 160 × 48 px from four corners: ground-truth corners for training and for experiment E2, LocNet corners for the end-to-end experiments (E3, E7, GUI). A crop cache stores the ground-truth crops with a 15% margin, so that corner jitter can still be applied during training.
- **Augmentation (train only)** aimed at the conditions the test subsets are named after, chosen from the subset descriptions and never from test results: brightness ±40%, contrast ±40% and low-light gamma 0.5–1.6 (DB); Gaussian and motion blur with probability 0.3 (Blur); rotation up to ±15° and perspective jitter of 6% of the plate size (Rotate, Tilt); corner jitter of up to 4 px before warping (imperfect localization). No horizontal flips, because they mirror characters.
- **Train-only fitting.** Normalization statistics, the HOG `StandardScaler` and PCA are fitted on training data only and then applied to val and test.
- **Known gap.** Validation comes from CCPD-Base, which is easier than the six test subsets, so validation accuracy overstates test accuracy. Model selection still uses validation only. The gap is measured in E4.

## 5. Methodology

```
image ─► LocNet (or HSV baseline) ─► 4 corners ─► warp 160×48 ─┬─► Model A: CRNN + CTC ───────────┬─► plate + confidence ─► accept / review
                                                               └─► Model B: segment + HOG + 3 SVM ─┘
```

All networks are written in this repository (`src/models/`). We use no `torchvision.models` and no pretrained weights.

### 5.1 Shared localization: LocNet and the HSV baseline

**LocNet** is a corner regressor. It has six blocks of [Conv 3×3, BatchNorm, ReLU] × 2 + MaxPool 2×2 with 32, 64, 96, 128, 192 and 256 channels, followed by global average pooling, FC 256, Dropout 0.3, FC 8 and a sigmoid. It outputs the four corners normalized to [0, 1]. Loss: Smooth L1 on the corners. Training: Adam with lr 1e-3, cosine decay over 30 epochs, batch 64; the epoch with the best validation IoU is kept. A first run with patience 5 stopped at epoch 10 while the learning rate was still near its peak and validation IoU still swung between 0.60 and 0.85, so LocNet was retrained over the whole schedule and the better of the two on validation was kept (`docs/decisions.md`, E5). Training images are decoded at half size and the photometric augmentation runs after the resize, which cut an epoch on Kaggle from 14 to 9 minutes without changing the corner targets. Parameters: 2.12 M (8.1 MB in float32).

**HSV baseline (no learning).** It masks blue in HSV, closes and opens the mask with rectangular kernels, keeps contours with an aspect ratio between 2 and 5 and an area of at least 0.2% of the image, scores them by area × fill ratio, and takes the corners of the best `minAreaRect`.

### 5.2 Model A: CRNN with CTC (deep learning)

- **CNN backbone:** four blocks [Conv 3×3, BatchNorm, ReLU, MaxPool] with 64, 128, 256 and 256 channels. The first two pools halve height and width, the last two halve height only, and a final (3, 1) pool gives a 256 × 1 × 40 feature map: 40 time steps for 7 characters.
- **Sequence model:** 2-layer BiLSTM, 128 hidden units per direction.
- **Head:** linear layer to 68 classes (33 provinces, 24 letters, 10 digits and the CTC blank), log-softmax, `nn.CTCLoss`.
- **Training:** Adam with a one-cycle schedule (max lr 1e-3), up to 40 epochs, batch 128, mixed precision on GPU, gradient clipping at 5. Early stopping compares (validation plate accuracy, −validation loss) lexicographically with patience 6. CTC sits at 0% plate accuracy for the first epochs while its loss still falls, so a plain accuracy monitor would stop training on that plateau.
- **Decoding:** grammar-constrained CTC prefix beam search with width 5. Position 1 may only emit a province, position 2 only a letter and positions 3–7 a letter or a digit, and only complete 7-character prefixes survive. Greedy best-path decoding is kept as the comparison point (E8).
- **Confidence:** per-character probabilities come from a Viterbi forced alignment of the decoded string to the network output. The plate confidence is their product.
- Parameters: 1.77 M (6.8 MB in float32).

### 5.3 Model B: segmentation + HOG + SVM (traditional)

- **Segmentation:** grayscale, Gaussian blur, Otsu binarization (inverted if the plate is light), removal of the frame rows and columns, then the vertical projection profile (ink per column). The standard plate layout (seven 45 mm characters, 12 mm gaps, a 34 mm gap after the second character, 440 mm in total) is fitted to that profile: a global scale (0.92–1.08) and shift (±6%) chosen to put the most ink inside the seven character slots and the least in the gaps, then each slot moved by up to ±2 px on its own. A second segmenter, which merges and splits projection-profile blobs until there are seven, runs alongside; when the two disagree by more than 0.4 of a slot width the plate is flagged.
- **Why the template.** Our first Model B used the merge/split segmenter directly. On validation it found seven boxes on 98.8% of plates but often in the wrong place: at 160 × 48 px the characters are about 16 px wide with 4 px gaps, they touch after binarization, and merging a narrow "1" with its neighbour shifts every later character. At positions 3–7 the SVM then output the neighbouring character 10–24% of the time, and full-plate accuracy was 55.6%. Fitting the template raised it to 87.8% (letters and digits: 77.5% → 96.1% character accuracy). The first version is kept as an E5 row. This was decided on validation only, so that Model B gets a real segmenter, not a strawman.
- **Features:** each character is resized to 20 × 40 px. Our own NumPy HOG uses unsigned gradients, 9 orientation bins, 5 × 5 cells and 2 × 2 blocks with L2-Hys normalization, giving 756 values per character. Then `StandardScaler` and PCA to 95% of the variance.
- **Classifiers:** three RBF SVMs that follow the plate grammar: provinces (slot 1), letters (slot 2) and letters + digits (slots 3–7). For each one, C ∈ {1, 10, 100} × γ ∈ {scale, 1e-3, 1e-2} is grid-searched on validation character accuracy. Training uses a province-stratified subset of 20,000 training plates with at most 3,000 characters per class, because RBF-SVC on all 280,000 characters is too slow.
- **Confidence:** the smallest decision margin (top-1 minus top-2 one-vs-rest score) over the seven characters.

### 5.4 Why the comparison is fair

Both models see the same plates, split, warped crop and output format, and are scored with the same metrics. The comparison runs twice: on ground-truth crops, which isolates recognition (E2), and on LocNet crops, which measures the end-to-end system (E3). Model B depends on segmentation and Model A does not. That difference is the subject of the discussion.

## 6. Experimental setup

- **Protocol.** One frozen split; every fitted parameter is fitted on train only; every model choice (early stopping, SVM grid, accept/review thresholds) is made on validation. The test set was opened once (`python -m src.eval.evaluate --split test --open-test-set`, in the last Kaggle stage) after all models and thresholds were frozen. The evaluation script leaves `reports/results/test/OPENED.txt` and refuses a second run.
- **Metrics.** Localization: IoU, accuracy at IoU > 0.7 (CCPD protocol) and mean corner error in pixels. Recognition: full-plate accuracy (all seven characters right), character accuracy (1 − CER), macro precision/recall/F1 over character classes, accuracy per position and accuracy without the province character, a confusion matrix for letters and digits. Statistics: bootstrap 95% CIs (2,000 resamples) and McNemar tests on paired plate correctness. Product: accuracy on accepted plates against coverage. Practical: parameters, model size, CPU latency p50/p95 at batch size 1.
- **Experiments.** E1 localization, E2 recognition on ground-truth crops, E3 end-to-end, E4 per-subset robustness and the validation-to-test gap, E5 ablations (validation only), E6 error analysis on 30 failures per model, E7 confidence and rejection, E8 greedy vs beam decoding, E9 CCPD-Green.
- **Hyperparameters.** All in `config.yaml`; every run folder stores its config and git hash.
- **Hardware.** Training and evaluation ran on Kaggle (NVIDIA Tesla T4 16 GB, 4 CPU cores, 31 GB RAM, PyTorch 2.11). Latency was measured on a laptop CPU (Intel Core i7-12700H, 14 cores, PyTorch 2.15 CPU build, Windows 11). Training time: LocNet 4.6 h (30 epochs), CRNN 14 min, HOG-SVM grid search 64 min on CPU. Evaluation of the 12,000 test images took 27 min.

## 7. Results

All numbers are on the test set (12,000 images, six subsets) unless marked *val*. Brackets are bootstrap 95% CIs. "GT crops" are warped with the ground-truth corners, "LocNet crops" with the predicted ones (end to end).

### 7.1 E1: localization

| | val IoU | val acc@0.7 | test IoU | test acc@0.7 | test corner error | test missed |
|---|---|---|---|---|---|---|
| LocNet | 0.917 | 99.6% | 0.821 | 87.2% | 12.8 px | 0 |
| HSV baseline | 0.591 | 60.2% | 0.383 | 36.2% | 131 px | 2,782 (23.2%) |

LocNet acc@0.7 per test subset: Rotate 96.3%, Tilt 90.9%, Blur 89.3%, Challenge 86.6%, DB 85.5%, FN 74.5%. The HSV baseline fails worst on DB (15.8%), where the blue of the plate is lost in the dark. Training over the whole schedule raised LocNet's val IoU from 0.850 (early-stopped at epoch 10) to 0.917 (`reports/figures/val/loss_locnet.png`).

### 7.2 E2 and E3: recognition and end to end

| Crops | Model | Plate acc. | Without province | Char acc. | Macro F1 |
|---|---|---|---|---|---|
| GT | A: CRNN | **81.6%** [80.9, 82.3] | 83.6% | 96.0% | 0.762 |
| GT | B: HOG-SVM | 30.1% [29.3, 30.9] | 33.8% | 70.3% | 0.434 |
| LocNet | A: CRNN | **70.3%** [69.5, 71.1] | 73.2% | 91.8% | 0.699 |
| LocNet | B: HOG-SVM | 20.8% [20.1, 21.6] | 24.3% | 63.4% | 0.364 |

Per position (GT crops), the CRNN reads 97.2% of provinces and 93.6–95.9% of characters 3–7; Model B reads 91.0% of provinces but only 59.5–64.0% of characters 3–7. McNemar on paired end-to-end correctness: the CRNN alone is right on 6,051 plates, the SVM alone on 116 (χ² = 5,710, p < 10⁻³⁰⁰); paired difference 49.5 points [48.6, 50.4]. The difference is significant on every subset and for both crop sources (largest p = 10⁻¹⁶⁰).

### 7.3 E4: robustness per subset and the validation–test gap

| Plate acc. | DB | Blur | FN | Rotate | Tilt | Challenge |
|---|---|---|---|---|---|---|
| A, GT crops | 68.2% | 69.7% | 86.1% | 95.1% | 89.9% | 80.8% |
| A, LocNet crops | 59.9% | 63.4% | 65.1% | 87.2% | 75.5% | 70.8% |
| B, GT crops | 24.1% | 8.0% | 32.2% | 58.1% | 37.1% | 21.4% |
| B, LocNet crops | 19.4% | 6.6% | 19.6% | 41.0% | 24.4% | 14.2% |

| | val (CCPD-Base) | test | gap |
|---|---|---|---|
| A, GT crops | 99.8% | 81.6% | −18.2 |
| A, LocNet crops | 99.6% | 70.3% | −29.3 |
| B, GT crops | 87.8% | 30.1% | −57.6 |
| B, LocNet crops | 82.3% | 20.8% | −61.5 |

![Accuracy per subset (test).](figures/test/results_table.png)

### 7.4 E5: ablations (validation only)

| Variant | val result |
|---|---|
| CRNN (main: CTC, BiLSTM, augmentation) | 99.76% plate acc. |
| CRNN without augmentation | 99.80% |
| CRNN without BiLSTM (conv only) | 99.85% |
| CRNN with 7 parallel heads instead of CTC | 99.14% |
| LocNet, early stopping (patience 5) | IoU 0.850, acc@0.7 93.8% |
| LocNet, whole cosine schedule (main) | IoU 0.917, acc@0.7 99.6% |
| HOG-SVM, projection merge/split segmentation | 55.5% |
| HOG-SVM, template segmentation (main) | 87.8% |
| HOG-SVM, template, no PCA | 87.7% |

### 7.5 E6: error analysis (30 end-to-end failures per model)

| Cause | A: CRNN | B: HOG-SVM |
|---|---|---|
| Localization (crop off the plate) | 13 | 6 |
| Tilt / rotation left in the crop | 13 | 2 |
| Blur | 3 | 0 |
| Segmentation | n/a | 22 |
| Wrong province only | 1 | 0 |

![Twelve random test images with the LocNet box, the ground truth (GT) and both reads (green: correct, red: wrong).](figures/test/qualitative.jpg)

The most frequent CRNN confusions are 8→B (160), D→0 (88), U→0 (60) and K→R (59): pairs that differ in a few strokes. Model B's segmentation check fired on 77.9% of test plates (59% on val); flagged plates were read correctly 14.2% of the time, unflagged 44.0%.

### 7.6 E7: confidence and rejection

| | threshold (val) | val coverage | val acc. accepted | test coverage | test acc. accepted |
|---|---|---|---|---|---|
| A: CRNN | 0.057 | 100% | 99.6% | 96.2% | 72.9% |
| B: HOG-SVM | 1.0025 | 44.0% | 98.0% | 8.9% | 58.4% |

![Accuracy on accepted plates against coverage (test, LocNet crops). Dashed: the 98% target; shaded: the target region.](figures/test/coverage.png)

Looking back at the test curve (not a valid operating point, since it uses test labels), the CRNN would reach 98% on accepted plates at 45.5% coverage; Model B never reaches it.

### 7.7 E8: decoding

Grammar-constrained beam search beats greedy decoding by 0.7 points on GT crops (81.6% vs 80.9%) and by 3.0 points end to end (70.3% vs 67.3%); on val the difference is 0.1 points. The constraint matters most when the crop is imperfect.

### 7.8 E9: CCPD-Green (out of distribution)

Neither model reads any of the 500 green plates fully correctly (0%), as expected for 8-character plates. Character accuracy on the first seven characters is 17.7% (CRNN) and 23.8% (SVM). Model B always outputs seven characters and accepts 1.4% of the plates; the CRNN outputs 7 characters for only 97 of the 500 plates, yet accepts 57.8% of them, all wrong.

### 7.9 Speed and size

| | LocNet | warp | recognizer | end to end p50 / p95 | size |
|---|---|---|---|---|---|
| A: CRNN | 85 ms | 0.2 ms | 26 ms | 106 / 133 ms | 8.1 + 6.8 MB |
| B: HOG-SVM | 85 ms | 0.2 ms | 235 ms | 318 / 352 ms | 8.1 + 27.5 MB |

Laptop CPU, batch 1, 200 val images, image loading excluded (`scripts/measure_latency.py`). On Kaggle's 4-core CPU the p95 was 103 ms (A) and 221 ms (B). Laptop timings varied with the thread count (6 threads: p50 42 ms, p95 114 ms for A), so we report the default setting.

## 8. Discussion

**Answer to the research question.** The segmentation-free CRNN reads 49.5 points more plates end to end than HOG + SVM (70.3% vs 20.8%), with a system less than half the size (14.9 vs 35.6 MB) and a recognizer nine times faster. The gain is largest on Blur (+57 points) and Challenge (+57), and smallest on DB (+41), FN (+46) and Rotate (+46). Both are reads of the same crops, so the difference is the recognizer's.

**Why Model B fails: segmentation, again.** 22 of 30 inspected SVM failures are segmentation errors, and the segmentation check fired on 78% of test plates. Where characters are blurred together or the crop is dark, the projection profile has no clear gaps, the template fit has nothing to lock on to, and every character after a wrong cut is wrong. The province and letter classifiers, which see the first two well-separated characters, stay near 86–91%. On validation the template segmenter had already lifted Model B from 55.5% to 87.8%, so it was not a strawman, but it was tuned to clean CCPD-Base plates. This is the classical argument for segmentation-free recognition, measured.

**The validation–test gap is the main result for the product.** Training and validation both come from CCPD-Base, the easy subset. Augmentation for brightness, blur, rotation and tilt did not close the gap: the CRNN drops 18 points on GT crops and 29 end to end. The E5 ablations could not show the value of augmentation either: on Base every CRNN variant is at 99.1–99.9%, so validation was at its ceiling. Ablations on Base cannot rank changes meant for hard conditions; a held-out slice of hard images (for example the official CCPD-Weather subset, which we did not use) would have been a better validation set.

**Thresholds do not transfer.** The accept/review rule was fixed on validation as "the lowest threshold with 98% accuracy on accepted plates". Validation is so easy that this accepted every CRNN read, and on test the CRNN accepted 96.2% at 72.9% accuracy, far below the target. The confidence itself still ranks well: with hindsight a 45% coverage at 98% would have existed. For a real gate the threshold must be calibrated on images from the gate's own camera, and checked again whenever the conditions change. Model B's margins rank poorly: its accuracy on accepted plates never reaches 98%.

**Accepting invalid strings.** When no 7-character path survives the grammar-constrained beam search, the decoder falls back to the greedy string. 3.1% of the CRNN's test reads are not 7 characters long, and 82% of those were still accepted. On green plates this was the majority of outputs. A format check (send anything that is not a valid plate to review) costs nothing. Computed afterwards on test, so only an indication, it would lower coverage to 93.7% and raise accepted accuracy to 74.9%.

**Localization costs 11 points.** The CRNN loses 11.3 points between GT and LocNet crops, and 13 of its 30 inspected failures start with a bad crop. FN is the hardest subset for LocNet (74.5% acc@0.7): plates very close to or very far from the camera are rare in Base. The 256 × 416 input squeezes the 720 × 1160 portrait image by 4.5 vertically, so a plate is only about 20 px tall for LocNet. Retraining over the whole schedule brought val IoU from 0.850 to 0.917 and end-to-end val accuracy from 98.5% to 99.6%. Early stopping with patience 5 on a noisy validation curve had stopped the first run too early.

**Speed.** LocNet takes about three quarters of the CRNN pipeline's time. The CRNN itself (26 ms) meets the budget easily; the target is missed because of the localizer. A smaller LocNet input, fewer channels or int8 quantization are the obvious next steps. Model B's segmentation and three RBF SVMs (235 ms, 27.5 MB of support vectors) cannot meet either target.

**Class imbalance.** 皖 is 95.9% of training provinces and 88.5% of test provinces. Macro F1 (0.70 for the CRNN end to end) is far below character accuracy (91.8%) because rare provinces and letters are read badly; one of the 30 inspected CRNN failures is a province-only error.

### Privacy

A licence plate is personal data under the GDPR once it can be linked to a vehicle owner, which a parking operator can usually do. A deployed gate should therefore process images in memory, keep only the plate string, timestamp and gate ID needed for billing, delete images right after reading, except for plates sent to review, which are deleted once a human has resolved them, and set a short retention period for the stored records. The Streamlit demo follows this: uploaded images are processed in memory and never written to disk.

### Dataset terms

CCPD is released by its authors for research use. We redistribute no CCPD images in the submission zip: the README gives download instructions, and the ten GUI sample images are only copied locally by `make samples`.

## 9. Conclusion and limitations

We built a parking-gate plate reader with one shared corner-regression localizer and two recognizers on the same perspective-corrected crop. On 12,000 test images from six hard CCPD subsets, the segmentation-free CRNN with CTC and grammar-constrained decoding reads 70.3% of plates end to end, against 20.8% for HOG + SVM with template segmentation (difference 49.5 points, p < 10⁻³⁰⁰). It is better on every subset, smaller (14.9 vs 35.6 MB with LocNet) and faster (133 vs 352 ms p95 on a laptop CPU). Model B is limited by segmentation, which fails when characters blur together.

Of the five targets, the CRNN system meets two (coverage 96.2%, size 14.9 MB) and misses accuracy on accepted plates (72.9% vs 98%) and latency (133 ms vs 100 ms). Model B misses all four. The system would not be ready for an unattended gate.

**Limitations.** (1) All training and validation data are CCPD-Base images from one city, 96% with the same province; validation overstated test accuracy by 18–62 points and made the ablations uninformative. (2) Thresholds chosen on such validation data do not transfer. (3) The localizer squeezes the image and costs 11 points; (4) 8-character green plates are not supported. (5) Latency was measured on one laptop with high run-to-run variation.

**Future work.** Validate and calibrate on hard held-out images (CCPD-Weather or images from the target camera); add the plate-format check to the accept rule; give LocNet an aspect-preserving input and test a lighter backbone; train on a province-balanced sample and on CCPD-Green with a variable-length CTC output.

## 10. AI usage declaration

We used Claude Code (Anthropic) as a coding assistant; every use is logged with date, member, task and what was kept in `docs/ai_usage_log.md`. It generated the first repository skeleton from our project plan (parser, model definitions, training and evaluation scripts, GUI, CI). It also found a working CCPD mirror, wrote the Kaggle pipeline, diagnosed the shifted segmentation in Model B and wrote the template segmenter, and drafted parts of this report.

As the only member of the group I reviewed every module myself. Each is covered by unit tests (69 tests) and checked against the run logs; numbers in this report come from the result files in `reports/results/`, not from the assistant. Design choices (research question, the two models, targets, protocol, thresholds rule) were fixed in the week-1 plan before any code was written.

## Appendix: contributions

This is a single-member group: all design, implementation, experiments and writing are by Võ Gia Bách, with AI assistance as declared in section 10. The week-1 plan assumed four members, each module with a builder and a reviewer from a different role. With one person, that review was replaced by unit tests for every module (`tests/`), CI, and the decision log (`docs/decisions.md`), where every change of plan is recorded with its reason.

## References

- Xu, Z. et al. (2018). Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline. *ECCV*.
- Shi, B., Bai, X., Yao, C. (2017). An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition. *IEEE TPAMI* 39(11).
- Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). Connectionist Temporal Classification. *ICML*.
- Dalal, N., Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. *CVPR*.
- Zherzdev, S., Gruzdev, A. (2018). LPRNet: License Plate Recognition via Deep Neural Networks. *arXiv:1806.10447*.
- Geifman, Y., El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. *NeurIPS*.
- McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika* 12(2).
