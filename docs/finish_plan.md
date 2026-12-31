# Two-week plan to finish the commercial release

Written 2026-12-22, when work was paused. 10 working days, from Wednesday 2026-12-23 to Tuesday 2027-01-05 (a holiday-adjusted calendar is your call).

## Where things stand at the pause

| Area | State |
|---|---|
| Round 1 (model → system) | **Done and tested.** Includes: REST API with API keys; SQLite event store; review queue; allowlist with validity dates; audit log and retention; multi-frame voting; weight manifest with SHA-256 checks; safe image decoding; webhooks and barrier trigger; non-root Docker image with compose file; new console tabs (review queue, events, allowlist). 87 tests pass. |
| Round 2 (accuracy) | **Half done.** 36,000 hard images and 9,065 green plates were extracted, all outside the frozen splits. Product splits are built: train 38,475, calibration 3,900, holdout 7,600, with no overlap. **CRNN fine-tuned: 73.4% → 96.0%** on hard calibration images with perfect crops; green plates 0% → 97.2%. Saved in `build/release/crnn.pt`. Also built: decoder for 7- and 8-character plates, test-time augmentation, ONNX backend (matches PyTorch to 6e-6), active-learning export, release calibration and holdout scripts (dry-run only). **Not done:** LocNet fine-tune (stopped at the pause), the real calibration and holdout run, CPU latency, the manifest. |
| Round 3 (deployable and trustworthy) | Not started, apart from `docs/operations.md`. |
| Commits | **Nothing committed.** All work is uncommitted on local branch `product`. `main` and the course submission are untouched. |

The LocNet fine-tune was the slow step: about 15 minutes or more per epoch on the laptop GPU, because JPEG decoding dominates. It needs either an overnight run or a pre-resized image cache (day 1).

---

## Week 1: finish the model release (round 2)

### Day 1: LocNet fine-tune
- **Done (2026-12-26):** half-size image cache (`python -m src.train.finetune loccache`, 38,475 images, 2.4 GB in `data/cache/loc/`, built in about 2.5 minutes).
- **Done (2026-12-26):** the run saves its state after every epoch. After a crash or power loss, repeat the same command with `--resume`.
- **Finished (2026-12-26):** 6 epochs, calibration IoU 0.783 → 0.865; IoU above 0.7 on 79.7% → 95.2% of images. The image cache was deleted afterwards to save disk space; rebuild it with `loccache` before training again.
- **Fallback:** the Kaggle T4 pipeline that already exists (`scripts/kaggle/build_kernel.py`). It needs your go-ahead to push code.
- **Exit:** `build/release/locnet.pt` with calibration IoU above the start value of 0.783.

### Day 2: assemble and measure the release
```
python -m src.onnx_backend export --weights build/release
python -m src.eval.release calibrate --weights build/release --device cuda      # ~15 min
python -m src.eval.release holdout   --weights build/release --baseline weights --device cuda   # ~30 min
python -m src.eval.release latency   --weights build/release                    # CPU
```
- **Release gate:** every condition in the holdout must beat the baseline. Easy-case (base) accuracy may drop at most 1 point. Automatic decisions must be at least 99% accurate, and the 95% Wilson interval must be reported. CPU p95 must be under 300 ms with TTA (the product target is under 800 ms per car).

**Result (2026-12-26): the release gate passed.** Holdout, 7,600 images, threshold 0.948:

| Condition | Old models | New models | Decided automatically | Accuracy of automatic decisions (95% CI) |
|---|---|---|---|---|
| All | 66.1% | **94.4%** | 86.0% | 99.4% (99.1 to 99.5) |
| Easy daylight | 100% | 99.8% | 99.7% | 100% (99.4 to 100) |
| Blur | 62.9% | 91.3% | 73.8% | 98.2% (97.0 to 99.0) |
| Dark / bright | 57.9% | 88.9% | 73.5% | 98.9% (97.9 to 99.4) |
| Far / near | 67.5% | 93.0% | 81.3% | 99.8% (99.1 to 99.9) |
| Rotation | 88.2% | 97.2% | 93.1% | 99.5% (98.7 to 99.8) |
| Challenge | 68.6% | 92.1% | 79.8% | 99.5% (98.7 to 99.8) |
| Rain / snow / fog | 97.6% | 99.0% | 98.2% | 99.8% (99.3 to 99.9) |
| Green plates | 0% | 96.0% | 93.8% | 99.3% (98.5 to 99.6) |

- CPU latency with TTA, ONNX backend: p50 96 ms, p95 118 ms. It was p95 507 ms until the ONNX sessions stopped busy-waiting (`src/onnx_backend.py`).
- Weak spots for day 4: blur and dark / bright are below 99% on their own. 41 wrong automatic decisions in total, 13 of them on blur.

### Day 3: iterate or freeze
**Done (2026-12-26):** released as `1.0.0-rc1` in `weights/`, with its manifest and the holdout results.

- If the gate fails, try in this order:
  1. more LocNet epochs;
  2. a calibration target of 99.0% instead of 99.5%;
  3. TTA off for latency.
- If it passes:
  - copy `build/release` to `weights/` on the `product` branch;
  - run `scripts/make_manifest.py --version 1.0.0-rc1`;
  - check that the model card tab shows the holdout table;
  - write the **Round 2** section of `docs/review_rounds.md` with the real numbers.

### Day 4: error analysis
- Sort holdout failures by cause: localization (IoU < 0.7) or recognition.
- Inspect the 50 worst wrong automatic decisions. A wrong automatic decision is the costly error.
- Make one targeted fix if it is cheap, for example a second localization pass on a zoomed crop, or more weight for the worst condition. Re-run the gate.

**Done (2026-12-30):** released as `1.0.0-rc2` in `weights/`, with its manifest and holdout results. The analysis (`python -m src.eval.error_analysis`) ran on `product_calib`, not on holdout failures, so the holdout chose nothing.

- **Causes** of the 200 wrong calibration reads: 108 were localization alone (fixed by perfect corners), 83 recognition alone, 9 both.
- **Wrong automatic decisions** (16 on calibration): 14 stay wrong with perfect corners. By eye, 5 of the 16 are label errors in CCPD, where the plate shows what the model read. Most of the others are nearly black, overexposed or badly blurred. The labels were not changed, and only wrong reads were inspected.
- **Fix:** a second LocNet pass on a window three plate widths wide (`loc_zoom` in `calibration.json`). It needs no training. The threshold was recalibrated to 0.960.
- **Gate re-run, the second use of this holdout:**

| 7,600 holdout images | rc1 | rc2 |
|---|---|---|
| Plate accuracy | 94.4% | **95.1%** (107 reads fixed, 56 broken, p < 0.001) |
| Decided automatically | 86.0% | 85.6% |
| Accuracy of automatic decisions (95% CI) | 99.4% (99.1 to 99.5) | 99.5% (99.3 to 99.6) |
| Wrong automatic decisions | 41 | 35 |
| Blur: decided / accuracy | 73.8% / 98.2% | 72.4% / 98.5% |
| Dark / bright: decided / accuracy | 73.5% / 98.9% | 71.7% / 99.2% |
| CPU p95 latency | 118 ms | 164 ms |

- No condition lost plate accuracy; easy daylight and rain / snow / fog are unchanged. Blur is still below 99%. Reading several frames per car is the next lever, and it needs field footage.

### Day 5: buffer, plus your tasks
- Use it as catch-up for days 1 to 4.
- **Your tasks** (see the list at the end): customer interviews, legal questions, market decision.

---

## Week 2: make it installable and trustworthy (round 3)

### Day 6: build and smoke-test the product
- `docker compose build && docker compose up -d`: both services healthy, `/readyz` reports `1.0.0-rc1`.
- Walk the curl flow from `docs/operations.md`: read, review, resolve, allowlist, webhook signature check.
- CI: add the ONNX and FastAPI requirements, and run the product tests on Python 3.11.
- **Exit:** a clean machine goes from clone to first read in under 15 minutes by following the docs.

**Done (2026-12-31).** From clone to ready took about 7.5 minutes; the base image and system packages were already cached. `scripts/smoke_docker.py` passes every check, including webhook and barrier signatures.
- CI already installed ONNX and FastAPI and passes on Python 3.11.
- Fixed: compose tried to pull the console image from Docker Hub on a clean machine.
- Fixed: package versions were not pinned. `requirements.lock` holds the tested ones.
- Docker needs about 3 GB of free memory; the first builds failed because other containers used it.

### Day 7: close the security gaps
- **Console login:** today the console has no login. Add OIDC through Streamlit's `st.login`, or require a reverse proxy with SSO, and document it.
- Add a per-key rate limit on `/v1/reads`, plus rotation instructions for API keys.
- Run `/security-review` on the branch and fix its findings.

**Done (2026-12-31).** Console accounts with lockout instead of OIDC, because a gatehouse PC often has no identity provider; SSO is possible at a proxy. Rate limit, key check before the upload is read, key rotation guide. The review found one medium issue, in the new deletion route, and it is fixed (see `docs/review_rounds.md`, R3).

### Day 8: load, soak and recovery
- 4 lanes × 1 read per 5 s for 1 hour against the API. Record p95 latency, memory growth (must be flat) and error rate.
- Kill the API mid-read and restart it: no corrupted database, pending reviews survive.
- Restore from a backup, and check that the retention purge deleted what it should.

**Done (2026-12-31), with one change:** the hour was compressed. Results in `reports/results/holdout/soak.json`.
- Planned load (4 lanes, one read per 5 s each) for one minute: p95 168 ms, no errors.
- 2,880 reads, as many as in that hour, sent in 4 minutes: no errors, memory between 698 and 703 MB. This finds memory that grows per read, **not** problems that need hours or days. Run a 24-hour test on the pilot machine.
- Three hard kills during reads: none of 224 confirmed reads and none of 19 pending reviews lost; ready again in about 3 s.
- Backup, restore and retention purge checked with the documented commands.

### Day 9: the trust pack
- `docs/privacy.md`:
  - lawful basis options under GDPR and PIPL;
  - a DPIA template for the car-park operator;
  - signage text;
  - retention and deletion-on-request procedure, with an `api` route to delete a plate's events.
- Update `docs/product_plan.md`:
  - the licence finding (CCPD is MIT);
  - the real holdout numbers;
  - what is still unproven.
- **Judge pass:** every number in the README, plan, model card and review document traces back to a file in `reports/results/`.
- Write the **Round 3** section of `docs/review_rounds.md`.

**Done (2026-12-31).** The lawful-basis and DPIA texts are templates and need a lawyer.

### Day 10: release candidate
- Commit on `product` (with your approval) and tag `v1.0.0-rc1`. Make sure `main` and the submission zip stay unchanged.
- Write a one-page pilot offer: shadow mode for 2 weeks, then live, with the KPIs from the plan.
- **Go/no-go checklist:**
  - release gate passed;
  - Docker smoke test passed;
  - security findings closed;
  - soak test passed;
  - privacy pack written;
  - legal answer received.

**Result (2026-12-31): go for a shadow-mode pilot, no-go for unattended live use.**

| Check | Status |
|---|---|
| Release gate | Passed; blur is still below 99% |
| Docker smoke test | Passed |
| Security findings | Closed |
| Soak test | Passed in compressed form; 24-hour test open |
| Privacy pack | Written; not checked by a lawyer |
| Legal answer | **Open (yours)** |

The tag is `v1.0.0-rc2`, matching the model release. The pilot offer is in [`pilot_offer.md`](pilot_offer.md), the next countries in [`expansion_plan.md`](expansion_plan.md).

---

## Only you can do these (start them on day 1; they take calendar time)

1. **Five customer interviews** (car-park operators, facility managers, one installer): price, current system, must-have integrations.
2. **Legal question to a lawyer or your university's tech-transfer office:**
   - does the MIT licence on CCPD cover commercial use of models trained on it?
   - what do you need for GDPR when processing plates at a customer's site?
3. **Market decision.** The model reads **Chinese** plates only. Selling in the EU needs EU plate data and retraining: weeks to months of work, not doable in these two weeks. If the EU is the target, this release becomes the technical demo, and data collection starts now.
4. **Field footage.** With the site owner's permission, 1 to 2 hours of real gate video. It is the only way to test multi-frame voting and real camera conditions; CCPD contains still photos.
5. **Approvals for me:**
   - committing on the `product` branch;
   - any GitHub push;
   - using Kaggle if the local GPU is too slow.
6. **Housekeeping:** regenerate the Kaggle API token (it was pasted in a chat), and decide whether the 5.6 GB of partial downloads in `data/_downloads` can be deleted. They are still the source of the extracted images.

## What "done" means after two weeks, honestly

You will have a **pilot-ready product for Chinese blue and green plates**:
- measured on a clean holdout;
- installable with Docker;
- with an API, a review workflow, an audit trail and documentation.

It will **not** be proven commercially. That takes:
- a paid pilot at a real site (the plan's Phase 3);
- real-camera evidence;
- legal sign-off;
- for the EU market, a new training dataset.
