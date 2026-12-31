# From course project to product: a commercial plan for the plate reader

Status: draft of 2026-12-22. Sections 1 to 4 describe the **course models**, before the product work; the update below comes first. Expansion to other countries: [`expansion_plan.md`](expansion_plan.md).

## Update 2026-12-31: release 1.0.0-rc2

| Topic | 2026-12-22 | Now | Evidence |
|---|---|---|---|
| Plates read fully right, hard images | 70.3% (course test set) | 95.1% (product holdout, 7,600 images; a different set) | `reports/results/holdout/summary.json` |
| Same holdout, course models | 66.1% | 95.1% | `docs/finish_plan.md`, day 2 |
| Automatic decisions that are correct | 72.9% (course test set) | 99.5% (95% CI 99.3 to 99.6) | `summary.json` |
| Decided automatically | 96.2%, too many of them wrong | 85.6% | `summary.json` |
| Green plates | 0% | 96.6% | `summary.json` |
| System around the model | none | API, console with accounts, review queue, audit log, Docker | `docs/operations.md` |
| Dataset licence | open | CCPD is MIT; whether that covers trained weights is a question for a lawyer | `docs/review_rounds.md`, R1-J3 |

**Still unproven:** live cameras, regions outside Anhui, reading several frames of a real car, and whether customers will pay. The 95% coverage target is not met.

---

## 1. Summary

The project is a well-built **research prototype**. It has clean code, frozen splits, honest evaluation and a working GUI. It is **not yet a product**. Three findings decide what comes next:

1. **It is not accurate enough on hard images.** On the held-out test set (blur, night, tilt, far away), Model A reads 70.3% of plates fully right. The accept threshold was frozen on easy validation images, so it auto-accepts 96% of cars and is wrong on 27% of them. A gate that lets the wrong car in, or keeps a paying customer out, one time in four is unsellable.
2. **It reads only one kind of plate.** Green new-energy plates (8 characters) score 0%. Yellow, white, black and two-row plates were never trained. Roughly half of new cars sold in China in recent years are new-energy vehicles, which carry green plates.
3. **It is a model, not a system.** There is no camera stream, no barrier control, no database, no API, no user accounts and no monitoring. Customers buy "the barrier opens for the right cars and I can see what happened", not a recognizer.

None of this is a dead end. The confidence score is informative: on the test set, the 45% of reads with confidence ≥ 0.955 are 98% correct. Better data, a stronger detector and voting over several video frames usually close most of this gap. The plan below takes the project from here to a paid pilot in about **9 months with a team of 3 to 4**, then to a repeatable product.

**Recommended positioning:** a privacy-first, on-premise **parking access box** for small and mid-size car parks (residential compounds, office car parks, hotels, hospitals). One edge device per lane, a simple web console, and an API. Price per lane per month. Don't compete head-on with camera makers who bundle ANPR for free. Win on easy setup, transparent accuracy, a human review workflow, and data that stays on site.

---

## 2. Where the project stands (evidence)

| Measure | Validation (easy, `ccpd_base`) | Test (hard: 6 conditions, 12,000 images) | OOD green plates |
|---|---|---|---|
| LocNet localization, IoU ≥ 0.7 | 99.6% | 87.2% | 3.2% |
| Model A (CRNN) full-plate accuracy, ground-truth crop | 99.8% | 81.6% | 0% |
| Model A full-plate accuracy, end to end | 99.6% | **70.3%** | 0% |
| Model A accuracy on accepted plates / coverage | 99.6% / 100% | **72.9% / 96.2%** | n/a |
| Model B (HOG + SVM) end to end | 82.3% | 20.8% | 0% |
| CPU latency p95, Model A end to end | | 103 ms (Kaggle CPU), 133 ms (laptop) | |
| Model size, LocNet + CRNN | | 14.9 MB | |

What the numbers say:

- **Localization costs about 11 points** (81.6% with perfect crops, 70.3% with LocNet crops). Fixing the detector is the cheapest big win.
- **The recognizer loses about 18 points on hard images** even with perfect crops. Dark/bright (`db`) and blur are the worst conditions. The most common confusions are 8↔B, D↔0, U↔0 and K↔R.
- **The confidence threshold is miscalibrated, but the confidence ranking is useful.** Trade-off on test (this uses test data, so it is an illustration, not a tuned value):

  | Auto-decide if confidence ≥ | Coverage (cars decided without a person) | Accuracy of those decisions |
  |---|---|---|
  | 0.057 (frozen on val) | 96% | 73% |
  | 0.5 | 76% | 87% |
  | 0.8 | 60% | 94% |
  | 0.955 | 46% | 98% |

  At product quality (≥ 99.5% on auto-decisions), a person would still have to handle more than half of the cars today. The product target is **≥ 95% coverage at ≥ 99.5% accuracy**.
- **Model B is not shippable.** It is 4x slower, larger than its size budget and 20% accurate. Keep it as a research baseline and drop it from the product.
- **Data bias.** CCPD comes from car parks in one region, so almost every plate starts with 皖. Accuracy for other provinces is unknown (one sample failure reads 甘 as 京).

---

## 3. What is missing (gap analysis)

Priority: **P0** blocks any paying customer, **P1** is needed for a sellable v1, **P2** comes later.

### 3.1 Recognition quality

| Gap | Why it matters | Priority |
|---|---|---|
| End-to-end accuracy on hard images is 70% | Wrong cars in, right cars out, angry customers | P0 |
| Threshold calibrated on easy data | Auto-accepts wrong reads | P0 |
| No green (8-character) plates | A large and growing share of cars | P0 |
| No yellow, white (police/military), black (HK/Macau/embassy), two-row or trailer (挂) plates | Trucks, buses, special vehicles at many sites | P1 |
| No "no plate / no car" detection; LocNet always returns a box | False events from empty frames, motorbikes, people | P0 |
| One plate per image | Queues at entries, two lanes in one camera view | P1 |
| Still images only | Real gates see 10 to 25 frames per car; voting across frames is the single biggest accuracy gain in practice | P0 |
| Province bias (mostly 皖) | Fails in other regions | P0 for any site outside Anhui |
| No vehicle attributes (colour, type, make) | Customers use them to cross-check and to search | P2 |
| Rain, snow, headlight glare, IR night cameras | The real conditions at a gate | P1 |

### 3.2 Product and system

| Gap | Priority |
|---|---|
| Camera ingestion (RTSP / ONVIF), motion or vehicle trigger, frame selection | P0 |
| Barrier control: relay output, RS-485 / Wiegand, or HTTP to the gate controller, with a manual override | P0 |
| Event store (plate, time, lane, decision, confidence, crop) with retention rules | P0 |
| Operator console: live lane view, **review queue**, one-click open, search | P0 |
| Access rules: allowlist / blocklist, schedules, visitor passes, tenant groups | P0 |
| REST API + webhooks for parking management, billing and building systems | P1 |
| User accounts, roles (operator, admin), audit log of every manual open | P1 |
| Multi-lane, multi-site management; offline operation when the network drops | P1 |
| Pay-per-use parking: entry/exit matching, duration, fee rules, payment integration | P2 (or integrate a partner) |

### 3.3 Engineering and operations (MLOps)

| Gap | Priority |
|---|---|
| Edge-optimised inference: ONNX export, INT8 quantization, NPU/GPU target (e.g. Jetson, RK3588-class boards) | P1 |
| Monitoring: per-lane coverage, review rate, latency, camera health, drift alerts | P1 |
| **Active-learning loop**: every human review becomes a labelled example and feeds retraining | P1 (this is the moat) |
| Model registry, versioned rollout, shadow mode, one-click rollback | P1 |
| Remote updates for devices in the field (signed images) | P1 |
| Load and soak tests (24/7 runtime, memory leaks, camera reconnects) | P1 |

### 3.4 Legal, privacy, compliance

| Gap | Priority |
|---|---|
| **Dataset licence**: check whether CCPD may be used to train a commercial model. Academic datasets are often non-commercial. If not allowed, retrain on owned or licensed data | P0 |
| Plates are personal data: under the GDPR in the EU, PIPL in China. You need a legal basis, signage, retention limits, deletion on request, and a DPIA for the operator | P0 |
| Data stays on premise by default; encrypted at rest; no images leave the site without consent | P1 |
| Third-party licences: avoid AGPL components in a closed product (e.g. Ultralytics YOLO is AGPL-3.0 unless you buy a licence). Prefer Apache/MIT models (YOLOX, RT-DETR, PaddleOCR-style recognizers) or your own | P0 |
| Electrical and radio certification of any hardware you sell (CE in EU, CCC in China) | P1 if you sell hardware |
| Product liability: contract terms for wrong opens, SLA, uptime commitments | P1 |

### 3.5 Business

| Gap | Priority |
|---|---|
| No chosen market: the model reads **Chinese** plates, but you are in Germany. EU plates are a different problem (different layouts, fonts, country codes) | P0 decision |
| No customer interviews, no pricing evidence | P0 |
| No differentiation against camera makers who bundle ANPR and established ANPR software vendors | P0 |
| No installer or reseller channel | P1 |

---

## 4. Market choice (decide first)

| Option | Plates to support | Pros | Cons |
|---|---|---|---|
| **A. China, small car parks** | Chinese (current model) | Model and data already fit; huge number of sites | Very crowded market, cheap bundled hardware, price pressure, hard to sell from abroad |
| **B. EU, privacy-first on-prem** (recommended) | EU plates (start with DE, AT, NL, then more) | GDPR concerns favour on-prem, transparent vendors; higher willingness to pay; you are based here | The recognizer must be retrained on EU data; the pipeline, evaluation and app carry over |
| **C. Developer API / SDK** | Both | No hardware, scales well | Competes on price and accuracy with established cloud APIs; needs large varied data |

The **architecture, tooling and evaluation discipline carry over** to any option; only the training data and character set change. Recommendation: **B**, with an SDK (C) as a later second line. Validate it with 15 to 20 customer interviews before spending on data collection (Phase 0).

---

## 5. Product definition (v1)

**Who buys:** facility managers of residential compounds, office parks, hotels, hospitals, and small parking operators with 1 to 20 lanes. Installers and security integrators resell it.

**Job to be done:** "The barrier opens within a second for cars that are allowed in. Everyone else gets a clear decision. I can see and fix every case the system was unsure about."

**v1 scope:**

1. Edge box per site (or software on the customer's PC), 1 to 4 lanes, IP camera via RTSP.
2. Vehicle trigger → best-frame selection → detection → recognition → **multi-frame vote** → decision in < 1 s.
3. Gate decision engine: allowlist / blocklist / schedules / visitor passes; near-match goes to review (already in `src/gate.py`).
4. Operator console (web): live lanes, review queue with one-click open/deny, event search, CSV export, allowlist management.
5. REST API + webhooks; relay output to the barrier.
6. On-premise storage with configurable retention (default 30 days for events, 72 h for images).
7. Remote, opt-in model updates.

**Non-functional targets:**

| Metric | Target |
|---|---|
| Accuracy of automatic decisions | ≥ 99.5% |
| Coverage (no human needed) | ≥ 95% in daylight, ≥ 90% at night |
| Trigger to barrier signal | p95 < 800 ms |
| Uptime | 99.9% per lane, keeps working offline |
| Setup time for a new lane | < 30 min without a data scientist |

---

## 6. Technical roadmap

### Phase 0: Decide and de-risk (weeks 1 to 3)
- 15 to 20 customer interviews: price, current system, pain points, must-have integrations.
- Legal: CCPD licence, GDPR/PIPL obligations, AGPL audit of planned components.
- Choose the market (section 4) and the first plate types.
- Freeze the **product metrics** above as the acceptance test.
- **Exit:** a written go/no-go with 3 letters of intent for a pilot.

### Phase 1: Model hardening (weeks 3 to 12)
1. **Data.**
   - Collect real gate footage from 2 to 3 friendly sites, with consent and signage.
   - Label it in a labelling tool; target 30k to 50k plates for the first market, covering night, rain and every plate type.
   - Add a **synthetic plate generator** (render fonts and layouts, then augment with blur, glare and perspective) for rare types.
2. **Detector.** Replace corner regression with a detector plus keypoint head (a single-stage detector with permissive licence). This gives multiple plates per image, a "no plate" result and better localization. Keep a corner refinement step for the warp.
3. **Recognizer.**
   - Variable length (7 and 8 characters, and EU formats).
   - Two-row plates: split rows or use an attention decoder.
   - Plate colour/type classification head.
   - Grammar-constrained decoding per plate type, already in place for blue plates.
4. **Calibration.** Temperature scaling on a **deployment-like calibration set**. Thresholds per lane and per condition (day/night), not one global number. Re-validate after every model update.
5. **Multi-frame voting.** Track the vehicle and combine 5 to 15 reads with a confidence-weighted character vote. Expect a large error reduction on blur and low light.
6. **Optimisation.** ONNX export, INT8 quantization, benchmark on the target edge board. Target < 30 ms per frame.
7. **Evaluation discipline** (keep what the course project did well):
   - frozen test sets per site and condition;
   - bootstrap confidence intervals;
   - a coverage-accuracy curve as the headline metric;
   - test sets opened only for releases.
- **Exit:** ≥ 99.5% accuracy at ≥ 90% coverage on the frozen field test set.

### Phase 2: System (weeks 8 to 20, overlaps Phase 1)
- Services:
  - `ingest`: RTSP, trigger, frame buffer.
  - `infer`: ONNX runtime.
  - `decide`: rules, using `src/gate.py`.
  - `io`: relay and webhooks.
  - `api`: FastAPI.
  - `console`: web UI.
- Storage: PostgreSQL for events and rules; local object store for crops; retention jobs.
- Console: React or similar. The Streamlit app is a prototype and stays the internal lab tool.
- Auth: roles, audit log, SSO for larger customers.
- Packaging: Docker Compose on the edge box; signed OTA updates; health reporting.
- Feedback: the review queue writes labelled examples to a training bucket (with consent), which feeds the active-learning loop.
- **Exit:** a lane runs 14 days unattended in the lab with a recorded camera feed.

### Phase 3: Paid pilot (months 6 to 9)
- 2 to 3 sites. Two weeks in **shadow mode** (read and log, a person still opens the gate), then live.
- Weekly metrics: coverage, accuracy of auto-decisions (audited sample), review time, wrong opens, uptime.
- **Exit:** pilot KPIs met for 4 consecutive weeks; at least 2 customers convert to paid contracts; a case study.

### Phase 4: Launch and scale (month 9 onward)
- Installer program, documentation, setup wizard, remote support.
- Second plate market, SDK/API line, parking-payment partner integrations.
- Certification for the hardware bundle, if you sell hardware.

### Architecture (target)

```
 IP camera ──RTSP──► ingest (trigger, best frames) ──► infer (detect ► warp ► read, ONNX)
                                                          │
                                         multi-frame vote ▼
  allowlist/rules ──► decide (src/gate.py logic) ──► relay / gate controller
                         │                    └────► webhooks / REST API ─► parking & billing systems
                         ▼
                 events DB + crops (retention) ──► operator console (live, review queue, search)
                         │
                         └── reviewed cases (consented) ──► training data ──► retrain ──► signed model update
```

---

## 7. Team and budget (rough, to refine in Phase 0)

| Role | When |
|---|---|
| ML engineer (you): data, models, evaluation | from day 1 |
| Backend / edge engineer: services, camera I/O, devices | from Phase 1 |
| Frontend engineer: console | from Phase 2 |
| Business / sales lead with parking or security background | from Phase 0 (can be a co-founder) |
| Part-time: labelling team, legal/DPO advice, hardware partner | as needed |

Main cost items: salaries; labelling (tens of thousands of plates); edge boards and cameras for pilots; cloud GPU for training (check whether free notebook platforms allow commercial work; budget for your own GPU time); legal review; insurance.

Funding paths: university spin-off programmes, startup grants for deep-tech founders, and pilot fees from the first customers.

---

## 8. Business model (hypotheses to test in Phase 0)

- **Subscription per lane per month**: software, updates, support, review console. Hardware sold at near cost or bought by the customer.
- **Setup fee** per site, done by installers who take a margin.
- **Usage-based API** for the SDK line later.
- Differentiators to test in interviews:
  - transparent, audited accuracy per site;
  - data stays on site;
  - a review workflow that keeps improving the model;
  - setup in under 30 minutes;
  - an open API.

Write down a price hypothesis before the interviews and test willingness to pay directly. Do not build a price from guessed market numbers.

---

## 9. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Accuracy target not reached in the field | Medium | High | Multi-frame voting, site calibration, the human review queue as a safety net, shadow mode before going live |
| Dataset licence forbids commercial use | Medium | High | Check in Phase 0; own field data; synthetic data |
| Camera makers bundle "good enough" ANPR for free | High | High | Sell the workflow (review, rules, API, privacy), not the recognizer |
| Privacy complaint or regulator action | Low to medium | High | Privacy by design, retention limits, DPIA templates for customers |
| Wrong open causes damage or a dispute | Medium | Medium | Conservative thresholds, audit log, contract terms, insurance |
| Hardware supply and support burden | Medium | Medium | Partner for hardware; software-only option |
| Small team, long sales cycles | High | Medium | Start with a niche (e.g. residential compounds) and installer partners |

---

## 10. What to do in the next two weeks

1. Run 5 customer interviews (parking operators, facility managers, one installer).
2. Get a written answer on the CCPD licence and on AGPL use in your planned stack.
3. Make the market decision (section 4).
4. In this repo:
   - export LocNet and the CRNN to ONNX;
   - measure CPU latency again with ONNX Runtime;
   - add a calibration script that fits temperature scaling on a held-out "hard" set;
   - prototype multi-frame voting on short video clips.
5. Record 1 to 2 hours of real gate video (with permission) to start a field test set.

---

## Appendix: interface changes made in this pass

The Streamlit app (`app/app.py`) became an operator-style console. The logic it needs lives in `src/gate.py`, with tests in `tests/test_gate.py`.

- **Gate decision card:**
  - The four outcomes are OPEN GATE, ACCEPTED, DENY ENTRY and SEND TO REVIEW, each with a plain-language reason.
  - The allowlist is set in the sidebar.
  - A read one character away from a registered plate goes to review instead of being denied.
- **Plate format check:**
  - Strings that are not valid plates (e.g. a 4-character read of a green plate) are never auto-accepted.
  - Before this, the frozen threshold accepted them.
- **Plate region check:** implausible shapes (wrong aspect ratio, tiny regions) are flagged.
- **Site threshold slider:**
  - The operator can raise the auto-decide threshold above the value frozen on validation.
  - The model card shows why that is needed.
- **Plate rendering:**
  - The read is shown as a styled plate.
  - Each character has a confidence bar; uncertain characters are highlighted.
- **Camera input** in addition to upload and samples.
- **Batch tab:** many images at once, with a crop thumbnail, decision, summary metrics and CSV export.
- **Event log tab:**
  - Every read in the session is logged, as text only, and can be exported to CSV.
  - Images are still never stored.
- **Model card tab:**
  - Shows the measured test performance per condition, the targets and the known limits.
  - Customers and operators see what the system can and cannot do.
- **Model B** moved into a comparison panel; the **Engineer view** toggle opens it with per-character tables.
- **Theme:** a light theme in `.streamlit/config.toml`; Docker now ships the theme and the result files that the model card reads.

**Next UI steps** for the real product:
- a live multi-lane view;
- a review queue with keyboard shortcuts;
- search by plate and time;
- rule management (schedules, visitor passes);
- user roles;
- a responsive layout for a tablet at the gatehouse.
