# Operations guide: install, run and maintain a site

This guide is for the person who installs the plate reader at a car park and keeps it running.

## 1. What runs on site

| Service | Port | Purpose |
|---|---|---|
| `api` | 8000 | REST API: reads plates, stores events, triggers the barrier, sends webhooks. Docs at `/docs`. |
| `console` | 8501 | Operator console: live reads, review queue, events, allowlist, model card. |
| volume `plate-data` | | SQLite event store (`/data/plate_events.sqlite3`). The only state on the box. |

Both services run from one image and share the volume. Nothing is sent off site unless you set a webhook URL.

**Hardware (minimum):** 4 CPU cores (x86-64 or ARM64), 4 GB RAM, 20 GB disk. No GPU is needed. Measured CPU latency is in the model card (`reports/results/holdout/latency.json`).

## 2. Install

```bash
git clone <repo> plate-reader && cd plate-reader
cp .env.example .env
docker compose build
docker compose run --rm --no-deps api python -c "import secrets; print(secrets.token_urlsafe(32))"   # an API key
docker compose run --rm --no-deps api python -m src.auth alice    # a console account; asks for a password
# edit .env: put the key in PLATE_API_KEYS and the account line in PLATE_CONSOLE_USERS
docker compose up -d
docker compose ps        # both services "healthy"
curl http://localhost:8000/readyz
```

Check the installation before connecting a barrier (use your own vehicle photos, including one hard to read):

```bash
python scripts/smoke_docker.py --key <one of PLATE_API_KEYS> --images "photos/*.jpg"
```

It walks the read, review and allowlist flow. The header of the script explains how to test the webhook and barrier trigger too.

Then open the console at `http://<box>:8501`. Every operator signs in with their own account, and decisions are recorded under that name. The console refuses to open until an account exists.

Both ports speak plain HTTP, so passwords and keys can be read on the network. Keep them on the gatehouse network, or put a reverse proxy with HTTPS in front. A customer with single sign-on can add it at that proxy; the console accounts still apply behind it.

## 3. Configure (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `PLATE_API_KEYS` | *(empty: API refuses all `/v1` calls)* | Comma-separated keys for `X-API-Key`. Use one key per integrating system, so a key can be revoked alone. The placeholder from `.env.example` is never accepted. |
| `PLATE_COUNTRY` | `cn` | Whose plates the site reads: `cn`, `de`, `vn` or `us`. **Only `cn` has a trained release**; with another value the API refuses to start until one is in `weights/<country>/`. Use one database per country (`PLATE_DB_PATH`). |
| `PLATE_CONSOLE_USERS` | *(empty: console stays closed)* | Comma-separated console accounts from `python -m src.auth <name>`. |
| `PLATE_RATE_LIMIT_PER_MIN` | `120` | Reads per minute and API key; more get `429` with `Retry-After`. `0` = no limit. |
| `PLATE_AUDIT_RETENTION_DAYS` | `365` | Audit entries older than this are deleted. They can name plates. |
| `PLATE_MIN_CONFIDENCE` | release calibration | Auto-decide threshold. Raise it to cut wrong automatic decisions further; each step up sends more cars to review. |
| `PLATE_TTA` | `1` | Test-time augmentation (5 views per frame). Turn off only if latency is critical. |
| `PLATE_BACKEND` | `onnx` | `onnx` (faster on CPU) or `torch`. |
| `PLATE_RETENTION_DAYS` | `30` | Events and crops older than this are deleted every hour. Pending reviews are kept. |
| `PLATE_STORE_CROPS` | `1` | Store the plate crop with each event (needed for the review queue and for retraining). |
| `PLATE_WEBHOOK_URL` / `PLATE_WEBHOOK_SECRET` | | POST every event as JSON, signed with HMAC-SHA256 in `X-Plate-Signature: sha256=<hex>`. |
| `PLATE_GATE_URL` | | POST `{"lane", "event_id", "reason"}` here when the gate must open (IP relay or barrier controller). |
| `PLATE_MAX_FRAMES` / `PLATE_MAX_UPLOAD_MB` | `16` / `15` | Request limits. |
| `PLATE_TORCH_THREADS` | auto | Inference threads per process. |

## 4. Integrate

Read a car (send 3 to 10 frames from the trigger; the frames are voted):

```bash
curl -s -H "X-API-Key: $KEY" -F lane=north -F images=@f1.jpg -F images=@f2.jpg -F images=@f3.jpg \
     http://localhost:8000/v1/reads
```

The response includes `plate`, `confidence`, `decision` (`OPEN`, `ACCEPT`, `DENY` or `REVIEW`), `reason`, `event_id`, per-frame reads and `model_version`. Other routes:

- `GET /v1/reviews` lists pending reviews.
- `POST /v1/events/{id}/resolve` takes `{"action": "OPEN"|"DENY", "plate": "...", "operator": "..."}`.
- `PUT` and `DELETE /v1/allowlist/{plate}` manage the allowlist. Outside China a plate without its gap or state gets `422`.
- `GET /v1/events?plate=&since=` searches events.
- `GET /v1/stats` and `GET /v1/audit` cover operations.
- `GET /v1/model` reports the model in use.
- `DELETE /v1/plates/{plate}` answers a deletion request (see [`privacy.md`](privacy.md)).

**Rotate an API key** without downtime for the integrating system:

1. Add the new key next to the old one in `PLATE_API_KEYS=old,new`, then run `docker compose up -d`.
2. Switch the integrating system to the new key.
3. Remove the old key and run `docker compose up -d` again. Do this at once if a key has leaked.

Remove a console account the same way when someone leaves. Each restart takes a few seconds; the barrier's own fallback covers them.

Verify a webhook in the receiver:

```python
import hashlib, hmac
expected = "sha256=" + hmac.new(SECRET.encode(), request_body, hashlib.sha256).hexdigest()
assert hmac.compare_digest(expected, request.headers["X-Plate-Signature"])
```

**The barrier must fail safe.** If the reader or the network is down, the barrier controller's own logic applies: an intercom, a ticket or a manual open. The reader never holds a barrier open.

## 5. Go live safely

1. **Shadow mode (2 weeks).** Run with no `PLATE_GATE_URL`. Operators open the gate as before. Every day, compare the reader's decisions with what the operator did (`GET /v1/events`).
2. **Calibrate on site.** Export the reviewed reads (`python scripts/export_reviews.py`), fine-tune (`python -m src.train.finetune crnn`), recalibrate on site data and publish a new release (section 6).
3. **Go live** by setting `PLATE_GATE_URL`. Watch `GET /v1/stats` daily for the first month. Investigate if the share of automatic decisions drops, or if operator corrections rise.

## 6. Update the model

A release is a folder containing:
- `locnet.pt`, `crnn.pt`, and the `.onnx` copies;
- `thresholds.json` and `calibration.json`;
- `manifest.json`, the hashes of all of the above.

```bash
python -m src.train.finetune crnn --out build/release           # (and locnet) on new data
python -m src.onnx_backend export --weights build/release
python -m src.eval.release calibrate --weights build/release --loc-zoom 3   # second, zoomed localization pass
python -m src.eval.release holdout   --weights build/release --baseline weights/cn
python scripts/make_manifest.py --weights build/release --version X.Y.Z --metrics reports/results/holdout/summary.json
```

Ship the release only if the holdout table is at least as good as the previous release in every condition. Copy the folder into `weights/cn/`, rebuild the image and run `docker compose up -d`.

The service refuses to start if any file does not match `manifest.json`. That is deliberate: weight files are code. Keep the previous image tag to roll back.

### Update from 1.0.0-rc2 or older

1. **Make a backup first** (section 7).
2. Rebuild the image and run `docker compose up -d`. The first start adds the country columns to the database, in one step that either completes or changes nothing.
3. If you set `PLATE_WEIGHTS_DIR=weights`, remove it: the Chinese release now sits in `weights/cn/`.

The older release cannot use the updated database. To go back, install the old image **and** restore the backup.

## 7. Back up and restore

The volume holds everything. Back it up while running (SQLite WAL is safe to copy with the sqlite backup API):

```bash
docker compose exec api python -c "import sqlite3; s=sqlite3.connect('/data/plate_events.sqlite3'); d=sqlite3.connect('/data/backup.sqlite3'); s.backup(d)"
docker compose cp api:/data/backup.sqlite3 ./backup-$(date +%F).sqlite3
```

Restore. The old `-wal` and `-shm` files must go too, or SQLite would mix the old database into the restored one:

```bash
docker compose stop
docker compose run --rm --no-deps -T api sh -c \
  'cat > /data/restore.tmp && rm -f /data/plate_events.sqlite3-wal /data/plate_events.sqlite3-shm && mv /data/restore.tmp /data/plate_events.sqlite3' \
  < backup-2027-01-31.sqlite3
docker compose up -d
```

A backup contains plates. Delete old backups on the same schedule as the events, and remove `/data/backup.sqlite3` after copying it.

## 8. Troubleshooting

| Symptom | Check |
|---|---|
| `401` from the API | `X-API-Key` header matches an entry in `PLATE_API_KEYS`. |
| `429` | More reads per minute than `PLATE_RATE_LIMIT_PER_MIN`. |
| Console says no accounts are configured | Set `PLATE_CONSOLE_USERS` (section 2). |
| Console account does not work | 5 wrong passwords lock an account for a minute. |
| `503 API keys are not configured` | `PLATE_API_KEYS` is empty in `.env`. |
| Service won't start: "does not match its SHA-256" | A weight file changed without a new manifest. Restore the release folder or rebuild the manifest from a trusted release. |
| Many reads go to review | Camera angle, focus, IR at night, or plates too small (under about 100 px wide). See the warnings in the read response, then re-aim or zoom. |
| `written by a newer release` | The database was updated by a newer image. Use that image again, or restore the backup made before the update. |
| `is not a German plate` (or another country) | The gap or the state is missing. Type `B-AB 1234`, `30A-123.45` or `CA:7ABC123`. |
| Slow reads | Use `PLATE_BACKEND=onnx`, set `PLATE_TORCH_THREADS` to the number of physical cores, or send fewer frames. |
| Disk filling up | Lower `PLATE_RETENTION_DAYS` or set `PLATE_STORE_CROPS=0` (this disables retraining from reviews). |

Logs are JSON lines on stdout (`docker compose logs api`), one per request, with `request_id`, path, status and time.
