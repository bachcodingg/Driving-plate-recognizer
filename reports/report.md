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
| Full-plate accuracy on accepted plates | ≥ 98% | all 6 test subsets | TBD | TBD |
| Coverage (share of plates accepted) | ≥ 85% | all 6 test subsets | TBD | TBD |
| Full-plate accuracy, no rejection | reported | all 6 test subsets | TBD | TBD |
| End-to-end CPU latency, batch 1 | p95 < 100 ms | laptop CPU | TBD | TBD |
| Total model size | < 20 MB | LocNet + recognizer | TBD | TBD |

Source: `reports/results/test/targets.json`. The thresholds behind the first two rows were chosen on validation and frozen before the test set was opened.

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

**LocNet** is a corner regressor. It has six blocks of [Conv 3×3, BatchNorm, ReLU] × 2 + MaxPool 2×2 with 32, 64, 96, 128, 192 and 256 channels, followed by global average pooling, FC 256, Dropout 0.3, FC 8 and a sigmoid. It outputs the four corners normalized to [0, 1]. Loss: Smooth L1 on the corners. Training: Adam with lr 1e-3, cosine decay over 30 epochs, batch 64; the epoch with the best validation IoU is kept. A first run with patience 5 stopped at epoch 10 while the learning rate was still near its peak and validation IoU still swung between 0.60 and 0.85, so LocNet was retrained over the whole schedule and the better of the two on validation was kept (`docs/decisions.md`, E5). Training images are decoded at half size and the photometric augmentation runs after the resize, which cut an epoch on Kaggle from 14 to a few minutes without changing the corner targets. Parameters: 2.12 M (8.1 MB in float32).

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

- **Protocol.** One frozen split; every fitted parameter is fitted on train only; every model choice (early stopping, SVM grid, accept/review thresholds) is made on validation. The test set was opened once with `make eval-test` after all models were frozen. The evaluation script leaves `reports/results/test/OPENED.txt` and refuses a second run.
- **Metrics.** Localization: IoU, accuracy at IoU > 0.7 (CCPD protocol) and mean corner error in pixels. Recognition: full-plate accuracy (all seven characters right), character accuracy (1 − CER), macro precision/recall/F1 over character classes, accuracy per position and accuracy without the province character, a confusion matrix for letters and digits. Statistics: bootstrap 95% CIs (2,000 resamples) and McNemar tests on paired plate correctness. Product: accuracy on accepted plates against coverage. Practical: parameters, model size, CPU latency p50/p95 at batch size 1.
- **Experiments.** E1 localization, E2 recognition on ground-truth crops, E3 end-to-end, E4 per-subset robustness and the validation-to-test gap, E5 ablations (validation only), E6 error analysis on 30 failures per model, E7 confidence and rejection, E8 greedy vs beam decoding, E9 CCPD-Green.
- **Hyperparameters.** All in `config.yaml`; every run folder stores its config and git hash.
- **Hardware.** Training and evaluation ran on Kaggle (NVIDIA Tesla T4 16 GB, 4 CPU cores, 31 GB RAM, PyTorch 2.11). Latency was measured on a laptop CPU (Intel Core i7-12700H, 14 cores, PyTorch 2.15 CPU build, Windows 11). Training time: LocNet TBD-LOC-TIME, CRNN 14 min, HOG-SVM grid search 64 min on CPU.

## 7. Results

TBD-RESULTS

## 8. Discussion

TBD-DISCUSSION

### Privacy

A licence plate is personal data under the GDPR once it can be linked to a vehicle owner, which a parking operator can usually do. A deployed gate should therefore process images in memory, keep only the plate string, timestamp and gate ID needed for billing, delete images right after reading, except for plates sent to review, which are deleted once a human has resolved them, and set a short retention period for the stored records. The Streamlit demo follows this: uploaded images are processed in memory and never written to disk.

### Dataset terms

CCPD is released by its authors for research use. We redistribute no CCPD images in the submission zip: the README gives download instructions, and the ten GUI sample images are only copied locally by `make samples`.

## 9. Conclusion and limitations

TBD-CONCLUSION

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
