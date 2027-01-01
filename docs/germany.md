# Germany: first results

Measured 2026-12-31. **This is a preview, not a release.** With `PLATE_COUNTRY=de` alone the gate refuses to start, because no German release is in the repository.

## Result

The whole chain on real photos: find the plate, cut it out, read it. A plate counts only if every character and the position of the gap are right.

| Photos | Plates | Found | Read completely right | 95% interval |
|---|---|---|---|---|
| Open Images, street photos | 96 (87 cars) | 96 | 94.8% | 88.4 to 97.8% |
| Zenodo, close-ups | 42 | 42 | 95.2% | 84.2 to 98.7% |
| **All test plates** | **138** | **138** | **94.9%** | **89.9 to 97.5%** |

- The reader was trained **only on drawn plates**. It never saw a real German plate.
- 7 plates were read wrongly. In none of them was the gap the only mistake; one (`M-GX 1234`, read as `MF-X1234`) also moved it.
- Six of the seven wrong reads had a confidence below 0.90. One, a drawn sample plate `AA-AA 111`, had 0.95.
- The test plates were opened once, after everything was fixed. Changes were tried on 61 other plates (72% right before the last changes, 97% after).

The release gate asks for 99.5% correct automatic decisions with the lower end of the interval at 99.0% or more. 138 plates cannot show that, however well they are read; it takes well over a thousand.

## What the numbers do not say

- **The test plates are easy to read.** They were picked from the photos by their blue band, at least 75 pixels wide, and only if the text was clear. Dirty, dark or blurred plates are missing, so a real gate will do worse.
- **One reader made the labels.** Claude read the plates by eye before any model saw them: the street photos twice, the Zenodo pictures once and compared with their file names. No person has checked them.
- **Hardly any two-row plates.** One car in the development photos, none in the test.
- **Not covered:** seasonal plates, authorities, army, diplomats, red dealer plates, plates without a blue band.
- Many Zenodo pictures look like product photos or drawings, not like cars in traffic.

## The detector

`src/models/detector.py` finds any number of plates and can answer "no plate"; the Chinese LocNet always returns one. Measured on the 2,065 test photos of Open Images, plates of all countries, threshold chosen on validation photos:

| | Share | 95% interval |
|---|---|---|
| Plates at least 40 pixels wide that were found | 85.7% | 84.1 to 87.1% |
| Detections that were really a plate | 95.7% | 94.7 to 96.5% |
| Photos with the plates painted over that still gave a detection | 17.9% | 16.3 to 19.6% |

The last row is **not** a clean false-alarm rate: the painted patch looks like an empty plate, and Open Images counts plates blanked by the photographer as plates. A set of gate photos without any car is still needed.

## At the gate (week 9, 2027-01-01)

A German release holds the detector instead of LocNet. China keeps LocNet and its reads are unchanged.

- **No plate:** nothing is read, and the event goes to review as "No plate found".
- **Several plates:** the widest one with a believable shape is read. If another is at least 60% as wide, a person decides. The 60% are a first guess.
- **Unclear shape:** read as one row and as two; the more confident read counts.

The whole gate on the 60 development photos, where it has to choose the plate itself (`reports/results/germany/gate_dev.json`):

| | Photos |
|---|---|
| Labelled plate chosen and read completely right | 55 |
| Labelled plate chosen, read wrong | 2 |
| Another plate in the photo chosen (street photos with several cars) | 3 |
| No plate found | 0 |
| Plates painted over: still taken for a plate | 3 |
| Plates painted over: read as a registered plate | 0 |

About 0.4 seconds per photo on the development laptop. **These numbers are too good:** the detector was trained on these very photos, so "0 not found" says little, and the reader was tried out on them. They show that the chain works, not how good it is. The 138 test plates are from other photos. **Every read still goes to review**, because there is no confidence threshold yet (week 14).

Try it, with the two trained models at hand:

```
python scripts/build_release.py --country de --reader build/de/crnn.pt --detector build/detector/detector.pt \
    --version 0.1.0-preview --out build/release/de
# then set PLATE_COUNTRY=de, PLATE_WEIGHTS_DIR=build/release/de and a PLATE_DB_PATH of its own
```

Do not set `PLATE_MIN_CONFIDENCE` for a preview: that would let it open the gate with a limit nobody has measured.

## Data

| Source | Used for | Terms |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), 8,157 photos with a plate | Detector: train, validation, test. Reader: 157 German plates for development and test | Boxes CC BY 4.0, photos listed as CC BY 2.0. Author and licence of each photo are saved in `data/openimages/credits.csv` |
| [EU License Plates, Zenodo](https://zenodo.org/records/3967850) | Reader: 42 of its 51 German plates, test only | CC BY 4.0, Adaptant Solutions AG |
| CCPD | Detector: training | As for the Chinese release |
| GL-Nummernschild, Gutenberg Labo | Plate typeface for drawn plates | Free, also commercially |

Photos, labels and fonts are **not** in this repository, because the photos and labels name real cars. Whether they may be used for a commercial product under the GDPR belongs in the legal check of the plan.

## Repeat it

```
python scripts/fetch_open_data.py openimages     # 5.5 GB of traffic, 2.5 GB on disk
python scripts/fetch_open_data.py zenodo
python scripts/fetch_open_data.py font
python -m src.train.train_detector --out build/detector --steps 14000
python -m src.train.train_country --country de --out build/de --steps 16000
python -m src.eval.detection --weights build/detector/detector.pt
python -m src.eval.real_plates --country de --group test --labels data/germany/labels.csv \
    --detector build/detector/detector.pt --weights build/de/crnn.pt
```

The reader measured here was trained in two parts: 4,000 of 8,000 planned steps, then 8,000 more with holders and side views (`--init`, `--seed 43`, `--lr 6e-4`). One run of 16,000 steps should be similar, but was not tried. The weights are in `build/` on the development PC, not in git.

## Next

1. More real German plates, including hard ones, labelled by a second person.
2. Done: the detector and the "no plate" answer are connected to the gate, for Germany only.
3. Fine-tune the reader on real plates from other cars than the test cars.
4. Seasonal plates: 5 turned up while labelling about 200 plates, so they are not rare.
5. Calibrate the confidence on real plates, then measure on a new, larger test set.
