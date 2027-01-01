# Expansion plan: Germany, Vietnam and the USA

Written 2026-12-31. Status: **phase 1 (country profiles) is built**, see section 9; phase 2 (Germany) has started. Durations are planning estimates for one developer, not measurements.

## Decisions (2026-12-31)

- **Order:** Germany, then Vietnam, then the USA.
- **Photos:** no car park is available for own photos, so real photos come from openly licensed public datasets, as with CCPD for China.
- **Vietnam:** the first release is for cars. Motorbikes come later.

What the second decision costs: public photos can train and test the models, but they do not replace the two weeks of shadow mode at a real site. Without a site, a country can reach "measured on public photos", not "released".

## 1. Recommendation

1. **Build country support once** (3 weeks): move everything China-specific into a country profile.
2. **Germany first** (about 10 weeks). One main layout, one official font, at most 8 characters, and a pilot here is easiest to reach.
3. **Vietnam second** (about 10 weeks). Cars first; two-row plates are needed, motorbikes are not. Partner with a site there.
4. **USA last, one state at a time** (about 12 weeks for the first). Every state has its own designs, and the state is part of the plate's identity.

**The bottleneck is legally usable photos, not code.** We found no public dataset that is large, labelled and cleared for commercial use for any of the three countries. Start collecting data before writing model code.

## 2. What is different

| | China (today) | Germany | Vietnam | USA |
|---|---|---|---|---|
| Example | 皖A·12345 | M-AB 1234 | 30A-123.45 | 7ABC123 + state |
| Characters | 7 or 8 | up to 8 [1] | 7 or 8 on most civilian plates | varies by state; often 6 or 7 |
| Rows | 1 | 1 or 2 | 1 or 2; motorbikes 2 | 1; some small stacked letters |
| Size (mm) | 440 × 140 | 520 × 110; two-row 340 × 200 [1] | long and short; confirm in QCVN 08:2024 [2] | about 300 × 150 [3] |
| Letters | 33 Chinese, 24 Latin | A to Z, Ä Ö Ü | Latin without I J O Q W, plus Đ [4] | A to Z |
| Colours | blue, green | black on white | white, yellow (commercial), blue (state), red (military) [4] | hundreds of designs |
| Front plate | yes | yes | yes for cars | not in about 22 states [3] |
| Main difficulty | done | the gap between town and letters | two rows, motorbikes, dirt | designs, state name |

Three details that would cause **wrong gate openings** if missed:

- **Germany: the gap carries meaning.** `B-AB 123` (Berlin) and `BA-B 123` (Bamberg) are different cars, but `normalize_plate` turns both into `BAB123`. The recognizer must read the gap, and the allowlist must store it. If the gap is uncertain, the read goes to review.
- **USA: the same number can exist in several states.** The allowlist key must be state + number. An unknown state goes to review.
- **Vietnam: D and Đ are different letters.** They must never be merged.
- **Vietnam: the gap carries meaning too** (found in phase 1). The car `29H-112.34` and the older motorbike `29-H1 1234` both become `29H11234` without it.

## 3. Data

### What exists

| Source | Content | Terms | Use |
|---|---|---|---|
| [EU License Plates, Zenodo](https://zenodo.org/records/3967850) | Cropped plates, mainly German, 2.8 MB | CC BY 4.0 | Yes, with attribution; tiny |
| [ELP](https://github.com/Emirismail/ELP) | Plates with character labels | "only for academic research, not for commercial use" | **No** |
| [OpenALPR benchmarks](https://github.com/openalpr/benchmarks) | Includes a US set of 222 images [5] | AGPL-3.0; photo rights unclear | **No**, unless a lawyer clears it |
| Roboflow community sets (Germany, Vietnam) | Many small projects | Different per project; not checked | Only after checking licence and photo origin |
| Vendors such as [Unidata](https://unidata.pro/datasets/germany-license-plate-detection-dataset/) | Large German sets | Paid | Get a quote and proof of the photos' legal origin |
| CCPD | 250,000+ Chinese photos | MIT | Yes: pre-training for finding plates |

### What we need per country

| Set | Size | Source |
|---|---|---|
| Synthetic plates | 200,000 | Generator with the country's layouts, characters and wear |
| Real training photos | 5,000 to 10,000 | Own capture with permission, pilot sites, or a vendor |
| Calibration | 1,000 | Real, different vehicles from training |
| Holdout | 2,500 | Real, different vehicles **and sites**; opened only for a release |

Why 2,500: to report 99.5% correct automatic decisions with a 95% interval that stays above 99%, we need about 2,000 automatic decisions. Results per condition (night, blur, two-row) need about as many each, or must be reported with a wide interval.

Rules:
- Split by vehicle, never by photo, so the same car cannot be in training and holdout.
- Synthetic images never count in calibration or holdout.
- Record source, permission and licence for every batch.
- Check the rights to each plate font before using it in the generator.

## 4. Technical design

**Decision: one shared plate finder, one recognizer per country, chosen by the site's configuration.** A site knows its country, a small recognizer is easier to improve, and a new country cannot make an existing one worse. The alternative, one model for all countries, mixes 33 Chinese characters into US reads and forces a full re-test of every country at each release.

Cost: foreign cars are common in Germany. A plate that does not fit the site's country goes to review at first; more EU formats come later.

| Today | Change |
|---|---|
| `src/data/charset.py`: one character table and one grammar | `src/countries/{cn,de,vn,us}.py`: characters, formats, sizes, colours, normalisation, display |
| `src/gate.py`: `PLATE_RE`, `normalize_plate` | Taken from the profile; Germany keeps the gap, the USA adds the state |
| `src/models/decode.py`: rules by position | Formats from the profile. Germany has variable lengths, so positions alone are not enough |
| `src/models/crnn.py`: fixed classes, 48 × 160 crop | Classes per profile. Two-row plates: cut into two rows, place side by side, read as one line |
| `src/engine.py`: accepts aspect ratio 1.5 to 6.5 | Range per layout; motorbike plates are closer to square and would be rejected today |
| LocNet: always returns one plate | Detector with "no plate" and several plates; also returns the layout (one or two rows) |
| `src/store.py`: plate is the allowlist key | Country and region columns, with a migration for existing databases |
| Console: blue or green plate drawing | Drawing and example text from the profile |
| `weights/`: one release | `weights/<country>/`, each with its own manifest, threshold and model card |

The US state is read by a small classifier on the whole plate. Low confidence in the state is treated like low confidence in the number.

**China must not change:** after the refactoring, all 7,600 holdout reads must be identical to release rc2. This compares outputs and tunes nothing.

## 5. Phases

| Phase | Weeks | Work | Exit gate |
|---|---|---|---|
| **0. Decide** | 1 to 2 | Legal check per country; vendor quotes; data permissions; one interested site per country | A legal way to get data for at least one country. **Otherwise stop here.** |
| **1. Country profiles** | 3 to 5 | Refactoring from section 4, database migration, synthetic generator | China unchanged; all tests pass |
| **2. Germany** | 6 to 15 | Capture and label; new detector; recognizer with gap; E and H plates; two-row; pilot in shadow mode | Release gate below |
| **3. Vietnam** | 16 to 25 | Cars, one-row and two-row plates; old and new formats; yellow and blue plates. Motorbikes later | Release gate |
| **4. USA, first state** | 26 to 37 | State classifier; most common designs; neighbouring states; rear-only cameras | Release gate, plus state accuracy |
| Each further state | 3 to 4 each | Data, calibration, holdout | Release gate |

**Release gate for every country**, on its own holdout:
- automatic decisions at least 99.5% correct, with the lower end of the 95% interval at 99.0% or more;
- at least 85% of cars decided automatically;
- CPU p95 below 300 ms;
- wrong gap (Germany), D/Đ (Vietnam) and state (USA) counted as wrong plates;
- two weeks of shadow mode at a real site before the gate depends on it.

If a country misses the gate twice, get more real data rather than tuning on the same set.

## 6. Law

To be confirmed by a lawyer in each country.

| | Main points | Product work |
|---|---|---|
| **Germany** | GDPR. No uniform position of the authorities on plate capture in car parks [6]. The Austrian authority reportedly stopped it at 350+ sites of one operator [7] | Balancing test, signs and DPIA (`privacy.md`); short retention |
| **Vietnam** | Personal Data Protection Law 91/2025, in force since 2026-01-01, with Decree 356/2025. Impact assessments; a filing within 60 days of starting a cross-border transfer [8] | Keep data on site; **taking Vietnamese photos to Germany for training is a transfer** |
| **USA** | Differs by state. California requires private operators to publish a usage and privacy policy; a law firm reports at least $2,500 per violation, and a 2026 ruling lets people sue when no policy is posted [9] | Policy template, access log, named custodian. Choose the first state after a legal check |

## 7. Cost drivers and risks

| Risk | Effect | Answer |
|---|---|---|
| No legal source of real photos | No measurable product | Phase 0 gate; own capture with permission; vendor |
| Synthetic training does not carry over to real photos | Low accuracy | Test on 500 real photos before scaling up |
| German gap read wrongly | Wrong car let in | Separate confidence for the gap; review when unsure |
| Too many US designs | Endless work | One state per release; other states go to review |
| Established competitors in Germany and the USA | Hard to sell | Customer interviews in phase 0, before the model work |
| Chinese release gets worse | Lost customers | Separate recognizers; the identical-output check |

To budget: photo purchase or capture, labelling, GPU time, one legal check per country, travel or a partner in Vietnam and the USA. Get quotes in phase 0; no prices are assumed here.

## 8. Next steps

1. ~~Confirm the order of the countries.~~ Decided: Germany, Vietnam, USA.
2. ~~Ask a car park for permission to photograph.~~ Decided: public datasets instead.
3. ~~Motorbikes in Vietnam.~~ Decided: later.
4. ~~Phase 1, which needs no new data.~~ Done.
5. ~~Train a first German recognizer on synthetic plates and test it on real ones.~~ Done, see section 10.
6. **Me:** connect the new detector to the gate for Germany, and collect harder German plates.
7. **You:** have a second person check the German labels.

## 9. Phase 1: what was built (2026-12-31)

| Planned | Built |
|---|---|
| Profiles | `src/countries/`: characters, formats, sizes, colours and the plate key for CN, DE, VN, US |
| Gate | A plate with the same characters as a registered one, but another gap or state, goes to review |
| Decoder | Beam search follows the formats of the country, with variable lengths. The gap is a character with its own confidence |
| Several frames | Frames vote on the gap first, so `B-AB123` and `BA-B123` cannot be mixed into a third plate |
| Two-row plates | Cut at half height and read as one line, the same way in training and at the gate |
| Database | Country and region columns; older databases are migrated at the first start |
| Weights | `weights/<country>/`; the engine refuses a release made for another country |
| Generator | `python -m src.data.plate_generator`: labelled synthetic photos for all four countries |

**Exit gate:** met on 2026-12-31. All 7,600 holdout reads are identical to release rc2: same plates, same confidences, same automatic decisions (`scripts/check_identical.py`, result in `reports/results/holdout/china_unchanged.json`). All tests pass.

**Not in phase 1**, although section 4 lists it:
- the detector that can answer "no plate" (phase 2; needs training data). Today's LocNet was trained on Chinese plates only.
- the US state classifier (phase 4). Until then every US read goes to review.

**Known limits:**
- The two-row crop, the German and Vietnamese grammars and the generator are tested on synthetic images only. No accuracy is claimed for any new country.
- Vietnamese and US sizes, letters and colours come from secondary sources. Check them against QCVN 08:2024 and the state's rules before training.
- German plates of authorities, the army, diplomats, seasonal and red dealer plates have no format yet. They go to review.
- US number formats differ by state; for now any 2 to 8 letters or digits are accepted.
- The generator uses a free stand-in font. Germany now has a copy of its real typeface (section 10).

## 10. Phase 2, first three weeks: Germany (2026-12-31)

| Planned | State |
|---|---|
| Real photos | 8,157 openly licensed street photos with plates; 199 German plates labelled |
| New detector with "no plate" | Built and measured. Connected to the German gate in week 9 |
| Recognizer with the gap | First version, trained on drawn plates only: 131 of 138 real test plates right (94.9%, interval 89.9 to 97.5%) |
| E and H plates, two rows | Drawn in training; too few real ones to measure |
| Pilot in shadow mode | Needs a site |

The release gate is **not** met and cannot be with 138 plates. Results, limits and next steps: [`germany.md`](germany.md). The risk "synthetic training does not carry over to real photos" has become smaller: it does for clear photos.

## Sources

1. [FZV Anlage 4](https://www.gesetze-im-internet.de/fzv_2023/anlage_4.html): sizes and the limit of eight characters.
2. [QCVN 08:2024/BCA, Circular 81/2024](https://bocongan.gov.vn/KND/vb/vbqp/Lists/GioiThieuVanBan/Attachments/1592/TT81.2024.TTBCA-QCVN%2008.2024.pdf): official Vietnamese plate standard. **Not read yet**; take the sizes from it.
3. [Wikipedia, plates of the United States](https://en.wikipedia.org/wiki/Vehicle_registration_plates_of_the_United_States): secondary source; check the front-plate list per state.
4. [Wikipedia, plates of Vietnam](https://en.wikipedia.org/wiki/Vehicle_registration_plates_of_Vietnam): secondary source; check against Circular 79/2024.
5. Image count from a search summary of [arXiv 2501.03374](https://arxiv.org/pdf/2501.03374); licence from the repository.
6. [Dr. Datenschutz](https://www.dr-datenschutz.de/erhebung-von-autokennzeichen-auf-parkplaetzen-ganz-deutschland/): article by a privacy consultancy.
7. [BornCity](https://borncity.com/news/parkplatz-ueberwachung-datenschutz-wird-zum-stolperstein/): news report, not the decision itself.
8. [CMS](https://cms.law/en/int/legal-updates/demystifying-vietnam-s-new-laws-regulating-data-and-navigating-key-compliance-for-businesses) and [FPF](https://fpf.org/wp-content/uploads/2026/01/January-2026-FPF-Issue-Brief-Making-Sense-of-Vietnams-Latest-Data-Protection-and-Governance-Regime-1.pdf): overviews, read through search summaries.
9. [Brownstein](https://www.bhfs.com/insight/californias-automated-license-plate-recognition-law-litigation-surge-following-bartholomew-v-parking-concepts-inc/): client alert on California Civil Code 1798.90.5 ff.
