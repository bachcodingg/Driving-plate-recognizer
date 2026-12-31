"""Console accounts and API rate limiting.

Console users live in PLATE_CONSOLE_USERS as `name:salt:hash` entries separated by commas. Create one with

    python -m src.auth alice          # asks for a password, prints the entry

Passwords are stored as salted scrypt hashes. After MAX_FAILURES wrong passwords an account is locked
for LOCK_SECONDS. Larger customers can put the console behind their own SSO proxy instead.
"""
from __future__ import annotations

import getpass
import hashlib
import hmac
import secrets
import sys
import threading
import time
from collections import deque

MAX_FAILURES = 5
LOCK_SECONDS = 60
MIN_PASSWORD = 10


def _scrypt(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)


def make_entry(name: str, password: str) -> str:
    name = name.strip()
    if not name or any(c in name for c in ":,\r\n"):
        raise ValueError("the user name must not be empty or contain ':' or ','")
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"use at least {MIN_PASSWORD} characters")
    salt = secrets.token_bytes(16)
    return f"{name}:{salt.hex()}:{_scrypt(password, salt).hex()}"


def parse_users(raw: str) -> dict[str, tuple[bytes, bytes]]:
    users = {}
    for entry in filter(None, (e.strip() for e in raw.split(","))):
        try:
            name, salt, digest = entry.split(":")
            users[name] = (bytes.fromhex(salt), bytes.fromhex(digest))
        except ValueError:
            raise ValueError("PLATE_CONSOLE_USERS: every entry must be name:salt:hash "
                             "(create it with `python -m src.auth <name>`)") from None
    return users


class Login:
    """Checks passwords and locks an account after repeated failures. One instance per process."""

    def __init__(self, users: dict[str, tuple[bytes, bytes]], clock=time.monotonic):
        self.users, self._clock = users, clock
        self._failures: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def check(self, name: str, password: str) -> bool:
        with self._lock:  # one attempt at a time: scrypt is slow on purpose
            known = name in self.users
            salt, digest = self.users.get(name, (b"\0" * 16, b"\0" * 64))
            count, since = self._failures.get(name, (0, 0.0))
            if count >= MAX_FAILURES:
                if self._clock() - since < LOCK_SECONDS:
                    return False
                count = 0
            # hash for unknown names too, so the response time does not reveal which names exist
            ok = hmac.compare_digest(_scrypt(password, salt), digest) and known
            if ok:
                self._failures.pop(name, None)
            elif known:
                self._failures[name] = (count + 1, self._clock())
            return ok


class RateLimiter:
    """Sliding one-minute window per key. `limit` 0 switches it off."""

    def __init__(self, limit: int, clock=time.monotonic):
        self.limit, self._clock = limit, clock
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def retry_after(self, key: str) -> int:
        """Count one request. 0 = allowed, otherwise the seconds to wait."""
        if self.limit <= 0:
            return 0
        with self._lock:
            now, hits = self._clock(), self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= 60:
                hits.popleft()
            if len(hits) >= self.limit:
                return max(1, int(60 - (now - hits[0])) + 1)
            hits.append(now)
            return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.auth <user name>")
    pw = getpass.getpass("password: ")
    if pw != getpass.getpass("repeat: "):
        sys.exit("the passwords differ")
    try:
        print(make_entry(sys.argv[1], pw))
    except ValueError as err:
        sys.exit(str(err))
