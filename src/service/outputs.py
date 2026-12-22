"""Outbound integrations: signed webhooks to the customer's systems and the barrier trigger.

Both run off the request thread and never block or fail a read. Configure with:
  PLATE_WEBHOOK_URL      POST every event as JSON here (parking management, billing, building systems)
  PLATE_WEBHOOK_SECRET   HMAC-SHA256 key; the signature goes in the X-Plate-Signature header
  PLATE_GATE_URL         POST {"lane": ..., "event_id": ...} here when the decision is OPEN
                         (an IP relay module or the barrier controller's HTTP interface)
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import threading
import urllib.request

log = logging.getLogger("plate.outputs")


def sign(body: bytes, secret: str) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _post(url: str, payload: dict, secret: str = "", timeout: float = 3.0, retries: int = 2) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "plate-reader"}
    if secret:
        headers["X-Plate-Signature"] = sign(body, secret)
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (URL comes from the operator's config)
                if 200 <= r.status < 300:
                    return
        except Exception as e:  # network errors must never break a read
            log.warning("POST %s failed (attempt %d): %s", url, attempt + 1, e)
    log.error("giving up on POST %s", url)


class Outputs:
    def __init__(self, webhook_url: str = "", webhook_secret: str = "", gate_url: str = ""):
        self.webhook_url = webhook_url or os.environ.get("PLATE_WEBHOOK_URL", "")
        self.webhook_secret = webhook_secret or os.environ.get("PLATE_WEBHOOK_SECRET", "")
        self.gate_url = gate_url or os.environ.get("PLATE_GATE_URL", "")

    def _bg(self, fn, *args) -> None:
        threading.Thread(target=fn, args=args, daemon=True).start()

    def event(self, payload: dict) -> None:
        if self.webhook_url:
            self._bg(_post, self.webhook_url, payload, self.webhook_secret)

    def open_gate(self, lane: str, event_id: int, reason: str) -> None:
        log.info("OPEN lane=%s event=%s reason=%s", lane, event_id, reason)
        if self.gate_url:
            self._bg(_post, self.gate_url, {"lane": lane, "event_id": event_id, "reason": reason},
                     self.webhook_secret, 1.5, 1)
