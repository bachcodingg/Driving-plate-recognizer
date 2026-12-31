"""Smoke test for a running installation: walks the flow in docs/operations.md over HTTP.

    python scripts/smoke_docker.py --key $KEY --images app/samples/*.jpg
    # also check the signed webhook and the barrier trigger; first put these in .env and restart:
    #   PLATE_WEBHOOK_URL=http://host.docker.internal:9009/hook
    #   PLATE_WEBHOOK_SECRET=<secret>
    #   PLATE_GATE_URL=http://host.docker.internal:9009/gate
    python scripts/smoke_docker.py --key $KEY --images ... --secret <secret> --listen 9009

Standard library only, so it runs on a clean machine. It writes test events and briefly changes one
allowlist entry: run it on a new installation, not on a live gate. Exit code 0 = every check passed.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import hmac
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OPERATOR = "smoke-test"
failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}", flush=True)
    if not ok:
        failures.append(name)
    return ok


def call(method: str, url: str, key: str | None = None, body: bytes | dict | None = None,
         content_type: str = "application/json") -> tuple[int, bytes]:
    headers = {"X-Operator": OPERATOR}
    if key:
        headers["X-API-Key"] = key
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    if body is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def read_plate(api: str, key: str, files: list[Path], lane: str = "smoke") -> tuple[int, dict]:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="lane"\r\n\r\n{lane}\r\n'.encode()]
    for f in files:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="images"; filename="{f.name}"\r\n'
                     "Content-Type: image/jpeg\r\n\r\n".encode() + f.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    status, raw = call("POST", f"{api}/v1/reads", key, b"".join(parts), f"multipart/form-data; boundary={boundary}")
    return status, json.loads(raw)


class Receiver:
    """Plays the customer's system: records what the service posts to /hook and /gate."""

    def __init__(self, port: int):
        self.got: list[tuple[str, str, bytes]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.got.append((self.path, self.headers.get("X-Plate-Signature", ""), body))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def wait(self, path: str, event_id: int, resolved: bool = False, timeout: float = 10) -> tuple[str, bytes] | None:
        end = time.time() + timeout
        while time.time() < end:
            for p, sig, body in list(self.got):
                d = json.loads(body)
                if p == path and d.get("event_id") == event_id and ("resolved" in d) == resolved:
                    return sig, body
            time.sleep(0.1)
        return None


def signed(got: tuple[str, bytes] | None, secret: str) -> bool:
    return got is not None and hmac.compare_digest(
        "sha256=" + hmac.new(secret.encode(), got[1], hashlib.sha256).hexdigest(), got[0])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--console", default="http://localhost:8501", help="empty = skip the console")
    ap.add_argument("--key", required=True, help="one of PLATE_API_KEYS")
    ap.add_argument("--images", nargs="+", required=True, help="vehicle photos; include one the reader is unsure about")
    ap.add_argument("--expect-version", help="fail unless /readyz reports this release")
    ap.add_argument("--listen", type=int, help="port for the local webhook and gate receiver")
    ap.add_argument("--secret", default="", help="PLATE_WEBHOOK_SECRET")
    a = ap.parse_args()
    api, key = a.api.rstrip("/"), a.key
    images = [Path(p) for pattern in a.images for p in sorted(glob.glob(pattern))]
    if not images:
        ap.error("no image matches --images")
    hooks = Receiver(a.listen) if a.listen else None

    # health and authentication
    check("GET /healthz", call("GET", f"{api}/healthz")[0] == 200)
    status, raw = call("GET", f"{api}/readyz")
    version = json.loads(raw).get("model_version")
    check("GET /readyz", status == 200 and (not a.expect_version or version == a.expect_version), f"model {version}")
    if a.console:
        check("console health", call("GET", f"{a.console.rstrip('/')}/_stcore/health")[0] == 200)
    check("no key is refused", call("GET", f"{api}/v1/events")[0] == 401)
    check("wrong key is refused", call("GET", f"{api}/v1/events", key + "x")[0] == 401)

    # reads: one event per image
    reads = []
    for f in images:
        status, r = read_plate(api, key, [f])
        if not check(f"read {f.name}", status == 200 and "event_id" in r, "" if status == 200 else str(r)):
            continue
        print(f"       {r['plate']} {r['confidence']:.3f} {r['decision']} {r.get('latency_ms', 0):.0f} ms")
        reads.append((f, r))
    status, r = read_plate(api, key, [images[0]] * 3)
    check("three frames in one read", status == 200 and r.get("frames") == 3)
    bad = Path(__file__)
    check("a file that is not an image is refused", read_plate(api, key, [bad])[0] == 422)

    # review queue
    unsure = next((r for _, r in reads if r["decision"] == "REVIEW"), None)
    if check("an unsure read goes to review", unsure is not None, "" if unsure else "add a blurred photo to --images"):
        eid = unsure["event_id"]
        pending = [e["id"] for e in json.loads(call("GET", f"{api}/v1/reviews?limit=1000", key)[1])]
        check("it is in GET /v1/reviews", eid in pending)
        status, raw = call("POST", f"{api}/v1/events/{eid}/resolve", key,
                           {"action": "DENY", "plate": unsure["plate"], "operator": OPERATOR, "note": "smoke test"})
        check("resolve it", status == 200 and json.loads(raw)["status"] == "resolved")
        pending = [e["id"] for e in json.loads(call("GET", f"{api}/v1/reviews?limit=1000", key)[1])]
        check("it left the queue", eid not in pending)
        if hooks:
            check("webhook for the resolved review is signed", signed(hooks.wait("/hook", eid, resolved=True), a.secret))

    # allowlist: a confident plate must open the gate once it is listed
    # only a plate that is not registered yet, so no real entry is changed
    known = {p["plate"] for p in json.loads(call("GET", f"{api}/v1/allowlist", key)[1])}
    sure = next(((f, r) for f, r in reads if r["decision"] in ("ACCEPT", "DENY") and r["plate"] not in known), None)
    if check("a clear read of an unregistered plate is decided automatically", sure is not None):
        f, r = sure
        url = f"{api}/v1/allowlist/{urllib.parse.quote(r['plate'])}"
        check("add to the allowlist", call("PUT", url, key, {"label": "smoke test"})[0] == 200)
        status, r2 = read_plate(api, key, [f])
        check("a listed plate opens the gate", status == 200 and r2["decision"] == "OPEN", r2.get("reason", ""))
        if hooks:
            check("webhook for a read is signed", signed(hooks.wait("/hook", r2["event_id"]), a.secret))
            check("barrier trigger is sent and signed", signed(hooks.wait("/gate", r2["event_id"]), a.secret))
        check("remove from the allowlist", call("DELETE", url, key)[0] == 200)

    # operations
    status, raw = call("GET", f"{api}/v1/stats", key)
    check("GET /v1/stats", status == 200, raw.decode())
    audit = json.loads(call("GET", f"{api}/v1/audit", key)[1])
    check("operator actions are in the audit log", any(e["actor"] == OPERATOR for e in audit))

    print(f"\n{len(failures)} failed: {', '.join(failures)}" if failures else "\nAll checks passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
