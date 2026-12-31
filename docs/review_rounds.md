# Commercial readiness review: three rounds

Each round reviews the plan (`docs/product_plan.md`) and the code from three angles, then fixes what it finds.

- **Judge:** are the claims backed by evidence, and would I sign off on selling this?
- **Product owner:** can a customer buy, install, use and trust it?
- **Senior engineer:** is the code safe, maintainable and operable in the field?

Findings are numbered by round: R1-J1 is round 1, judge, item 1. The **Fix** column says what changed, and where.

---

## Round 1: from model to system

### Judge

| # | Finding | Fix |
|---|---|---|
| R1-J1 | Accuracy on hard images is 70.3% end to end. The frozen threshold auto-accepts wrong reads. Not sellable as it stands. | Taken up in round 2: fine-tuning, calibration and a new holdout. |
| R1-J2 | **Root cause found:** every training image came from `ccpd_base` (easy daylight). Hard conditions were seen only through augmentation. That explains the drop from 99.6% on val to 70.3% on test. | Round 2: fine-tune on hard images that are outside every frozen split. |
| R1-J3 | The plan called the dataset licence an open P0 risk without checking it. | Checked: the CCPD README and LICENSE put the dataset and code under the **MIT licence**, which allows commercial use. Still open: whether MIT terms extend to trained weights, and the privacy status of real plates in the images. Both go to a lawyer. Plan updated. |
| R1-J4 | Nothing ties a set of weights to the metrics claimed for it. No version, no hash. | `weights/manifest.json` records the version, the SHA-256 of every model file and the metrics. `scripts/make_manifest.py` builds it; `src/manifest.py` checks it. |

### Product owner

| # | Finding | Fix |
|---|---|---|
| R1-P1 | No integration surface: a parking or billing system can't call the reader. | REST API in `src/service/api.py`: reads, events, review queue, allowlist, stats, audit and model info. Interactive docs at `/docs`. |
| R1-P2 | Events disappear when the browser closes. Nobody can work through uncertain reads. There's no record of who opened the gate manually. | `src/store.py`: an on-site SQLite event store, a review queue (pending, then resolved with operator name and corrected plate), and an audit table for every operator action. |
| R1-P3 | The allowlist is a text box per browser session: not shared and lost on refresh. | The allowlist is stored, with labels and validity dates (visitor passes). The console and API edit the same list, and every change is audited. |
| R1-P4 | Gates see 10 to 25 frames per car, but the product reads one photo. | `src/engine.py` reads a burst and votes per character, weighted by confidence. Both the console (multi-file upload) and the API (`images` list) accept bursts. |
| R1-P5 | No way to install it at a customer site. | Docker image (API by default) and `docker-compose.yml` with the API and console sharing one data volume. `.env.example` lists every setting. |
| R1-P6 | No barrier control or notifications. | `src/service/outputs.py`: HMAC-signed webhooks for each event, plus an HTTP trigger to the barrier controller on OPEN, including manual opens from the review queue. |

### Senior engineer

| # | Finding | Fix |
|---|---|---|
| R1-C1 | `torch.load(weights_only=False)` and `joblib.load` unpickle files, so a swapped weight file runs arbitrary code. Over-the-air model updates make this a real attack path. | `weights_only=True` for both checkpoints. Every model file is checked against its SHA-256 in the manifest before loading (`PLATE_VERIFY_WEIGHTS=1`, on in Docker). Tamper test in `tests/test_product.py`. |
| R1-C2 | Uploads are decoded with no size, pixel or format limits (decompression-bomb risk). | `src/imageio.py`: byte limit, 40 MP pixel limit, format allowlist, minimum size, EXIF rotation. Used by both the console and the API. |
| R1-C3 | Business logic (pipeline, decisions, logging) lives inside the Streamlit file. | A single `ReadEngine` is shared by the console and the API, so the UI only renders. |
| R1-C4 | No authentication. | API keys (`X-API-Key`, constant-time compare). The API is secure by default: with no keys configured, every `/v1` call is refused. Operator identity is required for every state change. |
| R1-C5 | The container runs as root and gives no logs a site engineer can read. | A non-root user (uid 10001), a data volume, healthchecks, JSON request logs with request IDs. |
| R1-C6 | No retention: plate data would be kept forever. | `PLATE_RETENTION_DAYS` (default 30) runs an hourly purge, which is audited. Pending reviews are never purged. |
| R1-C7 | New code has no tests. | 11 tests: voting, store, decoding limits, manifest tampering, API auth, the read, review and allowlist flow, and bad input. |

---

## Round 2: accuracy (releases 1.0.0-rc1 and rc2)

Numbers come from `reports/results/holdout/` (7,600 images never used for training, model selection or calibration). The table below gives rc1 numbers unless it says rc2; the results folder now holds rc2, and the rc1 files are in commit `094ed8d`.

### Judge

| # | Finding | Fix |
|---|---|---|
| R2-J1 | Hard-image accuracy was not sellable (R1-J1, R1-J2). | Both networks fine-tuned on hard images and green plates outside every frozen split. Holdout plate accuracy 66.1% → 94.4%. Easy daylight went from 100% to 99.8% (1 of 600 images wrong). |
| R2-J2 | The old accept threshold let wrong reads through: 79.7% accuracy on accepted holdout reads. | Threshold recalibrated on `product_calib`. The gate decides 86.0% of images automatically, 99.4% of them correctly (95% CI 99.1 to 99.5). |
| R2-J3 | **Partly open:** 41 automatic decisions were wrong. Blur (98.2%) and dark / bright (98.9%) are below 99% on their own. | Day 4 error analysis led to release 1.0.0-rc2 (second, zoomed localization pass): 35 wrong, blur 98.5%, dark / bright 99.2%. Blur remains open. |

### Product owner

| # | Finding | Fix |
|---|---|---|
| R2-P1 | Green new-energy plates could not be read at all. | 8-character plates supported: 96.0% on 1,000 holdout images. |
| R2-P2 | **Open:** all results come from CCPD still photos of one region. | Needs field footage and on-site calibration before going live. |

### Senior engineer

| # | Finding | Fix |
|---|---|---|
| R2-C1 | The ONNX backend, the product default, was slower than PyTorch (p95 507 ms). The latency check measured PyTorch only. | ONNX sessions no longer busy-wait: p95 118 ms on a laptop CPU. The check now measures the shipped backend. |
| R2-C2 | An interrupted fine-tune lost all progress. | State is saved every epoch; `--resume` continues. |
| R2-C3 | JSON files written on Windows got other line endings after a git checkout, so their SHA-256 would not match the manifest and the product would refuse to start. | Release JSON files are written with LF; model files are marked binary in `.gitattributes`. |

---

## Round 3: installable and trustworthy (2026-12-31)

### Judge

| # | Finding | Fix |
|---|---|---|
| R3-J1 | Stability was claimed, never measured. | Load, soak and kill tests in `scripts/soak_docker.py`; results in `reports/results/holdout/soak.json`. **Open:** a real 24-hour run. |
| R3-J2 | The product plan still quoted the course models as the current state. | Dated update at the top of `docs/product_plan.md`, with a source for each number. |
| R3-J3 | **Open:** no live camera, one region, no paying customer, no legal opinion. | Shadow-mode pilot (`docs/pilot_offer.md`). |

### Product owner

| # | Finding | Fix |
|---|---|---|
| R3-P1 | The documented install command failed on a clean machine: compose tried to download the console image. | Both services build locally. The smoke test covers the whole flow. |
| R3-P2 | A driver's deletion request could not be answered. | `DELETE /v1/plates/{plate}` and the procedure in `docs/privacy.md`. |
| R3-P3 | The restore instructions could mix the old database into the restored one. | New tested commands that also remove the old `-wal` and `-shm` files. |

### Senior engineer

| # | Finding | Fix |
|---|---|---|
| R3-C1 | The console had no login; anyone on the network could open the gate. | Accounts with scrypt hashes and lockout. In Docker the console stays closed until one exists. |
| R3-C2 | The placeholder key from `.env.example` worked as a real key. | It is never accepted. |
| R3-C3 | Uploads were read before the API key was checked. | Key, size and rate are checked from the headers first. |
| R3-C4 | A mistyped expiry date meant a visitor pass that never expired. | Dates are validated (`422`). |
| R3-C5 | Security review: the first version of the deletion route replaced raw text, so it could falsify the audit log and damage other plates' entries. | Only plate fields and whole plates are masked. Tests cover both cases. |
| R3-C6 | Deleted plates stayed readable in unused parts of the database file, even with SQLite's `secure_delete`. | A deletion request rebuilds the file and reports whether that worked. |
| R3-C7 | Plates appeared in the API log, and audit entries were kept forever. | Masked paths; `PLATE_AUDIT_RETENTION_DAYS`. |
| R3-C8 | Package versions were not pinned, so a rebuild could differ from the tested image. | `requirements.lock`. |
