"""REST API for the plate reader (FastAPI).

    uvicorn src.service.api:app --host 0.0.0.0 --port 8000
    open http://localhost:8000/docs for the interactive reference

Authentication: every /v1 route needs an `X-API-Key` header that matches one of PLATE_API_KEYS.
With no keys configured the API refuses all /v1 calls (secure by default). Health routes are open.
Operator actions record the `X-Operator` header (or the body's `operator`) in the audit log.
"""
from __future__ import annotations

import hmac
import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from ..auth import RateLimiter
from ..countries import get_profile
from ..engine import ReadEngine
from ..gate import OPEN
from ..imageio import ImageError, decode_image, encode_jpeg
from ..settings import Settings, get_settings
from ..store import Store
from .outputs import Outputs


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname, "logger": record.name,
             "msg": record.getMessage()}
        for k in ("request_id", "path", "status", "ms"):
            if hasattr(record, k):
                d[k] = getattr(record, k)
        return json.dumps(d, ensure_ascii=False)


def setup_logging() -> None:
    root = logging.getLogger("plate")
    if not root.handlers:
        h = logging.StreamHandler()
        h.setFormatter(JsonFormatter())
        root.addHandler(h)
        root.setLevel(logging.INFO)


log = logging.getLogger("plate.api")


# ---------------------------------------------------------------------- request bodies
class ResolveBody(BaseModel):
    action: str = Field(pattern="^(OPEN|DENY|open|deny)$", description="what the operator decided")
    plate: str | None = Field(None, description="corrected plate, if the read was wrong")
    operator: str | None = None
    note: str = ""


class PlateBody(BaseModel):
    label: str = ""
    valid_from: str | None = Field(None, description="ISO date or time; empty = always")
    valid_until: str | None = None


class AllowlistBody(BaseModel):
    plates: list[str]


def create_app(settings: Settings | None = None, engine: ReadEngine | None = None,
               store: Store | None = None, outputs: Outputs | None = None) -> FastAPI:
    setup_logging()
    s = settings or get_settings()
    state: dict = {}
    profile = get_profile(s.country)
    limiter = RateLimiter(s.rate_limit)
    max_body = int((s.max_frames * s.max_upload_mb + 1) * 2**20)

    def key_error(key: str | None) -> tuple[int, str] | None:
        if not s.api_keys:
            return 503, "API keys are not configured (set PLATE_API_KEYS)"
        # bytes: compare_digest rejects non-ASCII strings, and headers may contain them
        if not key or not any(hmac.compare_digest(key.encode(), k.encode()) for k in s.api_keys):
            return 401, "missing or invalid X-API-Key"
        return None

    def log_path(path: str) -> str:
        """Plates are personal data and logs have no retention period, so keep them out of the log."""
        head, sep, rest = path.partition("/v1/plates/") if "/v1/plates/" in path else path.partition("/v1/allowlist/")
        return f"{head}{sep}*" if rest else path

    def refuse(request: Request) -> JSONResponse | None:
        """Checks that must run before the body is read, so strangers cannot fill the disk with uploads."""
        if not request.url.path.startswith("/v1/"):
            return None
        key = request.headers.get("X-API-Key")
        if (err := key_error(key)) is not None:
            return JSONResponse({"detail": err[1]}, status_code=err[0])
        if request.method in ("POST", "PUT"):
            length = request.headers.get("Content-Length", "")
            if not length.isdigit():
                return JSONResponse({"detail": "Content-Length required"}, status_code=411)
            if int(length) > max_body:
                return JSONResponse({"detail": f"request is larger than {max_body // 2**20} MB"}, status_code=413)
        if request.method == "POST" and request.url.path == "/v1/reads":
            if wait := limiter.retry_after(key):
                return JSONResponse({"detail": f"more than {s.rate_limit} reads per minute"}, status_code=429,
                                    headers={"Retry-After": str(wait)})
        return None

    def purge_loop(stop: threading.Event) -> None:
        while not stop.wait(3600):
            try:
                state["store"].purge(s.retention_days, audit_days=s.audit_retention_days)
            except Exception as e:  # keep the loop alive
                log.error("retention purge failed: %s", e)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["engine"] = engine or ReadEngine(s.config_path, s.weights_dir, verify=s.verify_weights, threads=s.threads,
                                              backend=s.backend, country=profile)
        state["store"] = store or Store(s.db_path, profile)
        state["outputs"] = outputs or Outputs()
        state["sem"] = threading.Semaphore(2)  # at most 2 concurrent inferences per process
        state["store"].purge(s.retention_days, audit_days=s.audit_retention_days)
        stop = threading.Event()
        threading.Thread(target=purge_loop, args=(stop,), daemon=True).start()
        if not s.api_keys:
            log.warning("PLATE_API_KEYS is empty: every /v1 request will be refused")
        log.info("ready: %s plates, model %s, db %s", profile.name, state["engine"].version, s.db_path)
        yield
        stop.set()
        if store is None:
            state["store"].close()

    app = FastAPI(title="Plate reader API", version="1.0.0", lifespan=lifespan,
                  description="Read licence plates, decide gate access, review uncertain reads.")

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("X-Request-ID", "")[:64] or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = refuse(request) or await call_next(request)
        response.headers["X-Request-ID"] = rid
        log.info("request", extra={"request_id": rid, "path": log_path(request.url.path), "status": response.status_code,
                                   "ms": round((time.perf_counter() - t0) * 1000, 1)})
        return response

    def auth(x_api_key: str | None = Header(None)) -> None:
        # already checked in `refuse`; kept so that no route depends on the middleware alone
        if (err := key_error(x_api_key)) is not None:
            raise HTTPException(*err)

    def actor(x_operator: str | None, body_operator: str | None = None) -> str:
        name = (body_operator or x_operator or "").strip()
        if not name:
            raise HTTPException(422, "operator name required (X-Operator header or body.operator)")
        return name[:80]

    # ------------------------------------------------------------------ health
    @app.get("/healthz", tags=["health"])
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz", tags=["health"])
    def readyz():
        e = state.get("engine")
        if e is None or (e.reader.crnn is None and e.reader.svm is None):
            return JSONResponse({"status": "not ready"}, status_code=503)
        return {"status": "ready", "model_version": e.version}

    v1 = [Depends(auth)]

    # ------------------------------------------------------------------ reads
    @app.post("/v1/reads", tags=["reads"], dependencies=v1)
    def create_read(images: list[UploadFile] = File(..., description="1..N frames of the same vehicle"),
                    lane: str = Form("default", max_length=40),
                    record: bool = Form(True, description="store the event and trigger outputs"),
                    trigger_gate: bool = Form(True, description="send OPEN to the barrier controller")):
        if not 1 <= len(images) <= s.max_frames:
            raise HTTPException(422, f"send between 1 and {s.max_frames} images")
        frames = []
        for f in images:
            data = f.file.read(int(s.max_upload_mb * 2**20) + 1)
            try:
                frames.append(decode_image(data, int(s.max_upload_mb * 2**20)))
            except ImageError as e:
                raise HTTPException(422, f"{f.filename}: {e}") from e
        st = state["store"]
        with state["sem"]:
            result = state["engine"].read_frames(frames, st.active_plates(), localizer=s.localizer, tta=s.tta,
                                                 min_confidence=s.min_confidence, with_model_b=False)
        body = result.to_dict()
        body["lane"] = lane
        if record:
            crop = encode_jpeg(result.best.crop) if (s.store_crops and result.best is not None
                                                     and result.best.crop is not None) else None
            body["event_id"] = st.add_event(body, lane, crop)
            state["outputs"].event(body)
            if trigger_gate and result.decision.action == OPEN:
                state["outputs"].open_gate(lane, body["event_id"], result.decision.reason)
        return body

    # ------------------------------------------------------------------ events and reviews
    @app.get("/v1/events", tags=["events"], dependencies=v1)
    def list_events(plate: str | None = None, decision: str | None = None, status: str | None = None,
                    lane: str | None = None, since: str | None = None, until: str | None = None,
                    limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
        return state["store"].list_events(plate=plate, decision=decision, status=status, lane=lane, since=since,
                                          until=until, limit=limit, offset=offset)

    @app.get("/v1/events/{event_id}", tags=["events"], dependencies=v1)
    def get_event(event_id: int):
        e = state["store"].get_event(event_id)
        if e is None:
            raise HTTPException(404, "event not found")
        return e

    @app.get("/v1/events/{event_id}/crop", tags=["events"], dependencies=v1,
             responses={200: {"content": {"image/jpeg": {}}}})
    def get_crop(event_id: int):
        e = state["store"].get_event(event_id, with_crop=True)
        if e is None or not e.get("crop"):
            raise HTTPException(404, "no crop stored for this event")
        return Response(e["crop"], media_type="image/jpeg")

    @app.get("/v1/reviews", tags=["events"], dependencies=v1)
    def reviews(limit: int = Query(100, ge=1, le=1000)):
        return state["store"].pending_reviews(limit)

    @app.post("/v1/events/{event_id}/resolve", tags=["events"], dependencies=v1)
    def resolve(event_id: int, body: ResolveBody, x_operator: str | None = Header(None)):
        who = actor(x_operator, body.operator)
        try:
            e = state["store"].resolve(event_id, body.action, who, body.plate, body.note)
        except KeyError:
            raise HTTPException(404, "event not found") from None
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        if e["final_action"] == OPEN:
            state["outputs"].open_gate(e["lane"], event_id, f"manual open by {who}")
        state["outputs"].event({"event_id": event_id, "resolved": e})
        return e

    # ------------------------------------------------------------------ allowlist
    @app.get("/v1/allowlist", tags=["allowlist"], dependencies=v1)
    def get_allowlist(active_only: bool = False):
        return state["store"].allowlist(include_expired=not active_only)

    @app.put("/v1/allowlist/{plate}", tags=["allowlist"], dependencies=v1)
    def put_plate(plate: str, body: PlateBody, x_operator: str | None = Header(None)):
        try:
            return state["store"].upsert_plate(plate, actor(x_operator), body.label, body.valid_from, body.valid_until)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    @app.delete("/v1/allowlist/{plate}", tags=["allowlist"], dependencies=v1)
    def delete_plate(plate: str, x_operator: str | None = Header(None)):
        if not state["store"].remove_plate(plate, actor(x_operator)):
            raise HTTPException(404, "plate not on the allowlist")
        return {"deleted": profile.normalize(plate)}

    @app.put("/v1/allowlist", tags=["allowlist"], dependencies=v1)
    def replace_allowlist(body: AllowlistBody, x_operator: str | None = Header(None)):
        plates = {profile.normalize(p) for p in body.plates if profile.normalize(p)}
        try:
            return {"count": state["store"].replace_allowlist(plates, actor(x_operator))}
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    # ------------------------------------------------------------------ privacy
    @app.delete("/v1/plates/{plate}", tags=["privacy"], dependencies=v1)
    def erase_plate(plate: str, include_allowlist: bool = Query(False, description="also remove the registration"),
                    x_operator: str | None = Header(None)):
        """Deletion request (GDPR Art. 17): remove every event and crop of this plate and mask it in the audit log."""
        try:
            return state["store"].erase_plate(plate, actor(x_operator), include_allowlist)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err

    # ------------------------------------------------------------------ operations
    @app.get("/v1/stats", tags=["operations"], dependencies=v1)
    def stats(since: str | None = None):
        return state["store"].stats(since)

    @app.get("/v1/audit", tags=["operations"], dependencies=v1)
    def audit(limit: int = Query(200, ge=1, le=2000)):
        return state["store"].audit_log(limit)

    @app.get("/v1/model", tags=["operations"], dependencies=v1)
    def model():
        e = state["engine"]
        m = e.reader.manifest or {}
        return {"version": e.version, "country": profile.code, "threshold": e.default_threshold(), "calibration": e.calibration,
                "metrics": m.get("metrics", {}), "files": m.get("files", {}), "tta": s.tta,
                "localizer": "detector" if e.reader.detector is not None else s.localizer, "backend": e.reader.backend}

    return app


app = create_app()
