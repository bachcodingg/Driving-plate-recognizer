"""Runtime settings for the product (API, console, store), read from environment variables.

Every setting has a safe default so the console runs after cloning. In production set at least
PLATE_API_KEYS and PLATE_DB_PATH (see docs/operations.md).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .countries import get_profile
from .utils.config import REPO_ROOT


PLACEHOLDER_KEY = "change-me"   # .env.example value: never accepted as a real key


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else REPO_ROOT / p


@dataclass(frozen=True)
class Settings:
    # which country's plates this site reads: cn, de, vn or us. Only cn has a trained release.
    country: str = field(default_factory=lambda: get_profile(_env("PLATE_COUNTRY", "")).code)
    config_path: Path = field(default_factory=lambda: _path(_env("PLATE_CONFIG", "config.yaml")))
    # empty = the country's release, weights/<country>
    weights_dir: Path | None = field(default_factory=lambda: (
        _path(_env("PLATE_WEIGHTS_DIR", "")) if _env("PLATE_WEIGHTS_DIR", "") else None))
    db_path: Path = field(default_factory=lambda: _path(_env("PLATE_DB_PATH", "var/plate_events.sqlite3")))
    # comma-separated API keys; empty = API refuses every request except health checks
    api_keys: tuple[str, ...] = field(default_factory=lambda: tuple(
        k.strip() for k in _env("PLATE_API_KEYS", "").split(",") if k.strip() and not k.strip().startswith(PLACEHOLDER_KEY)))
    # reads per minute and API key; 0 = no limit
    rate_limit: int = field(default_factory=lambda: int(_env("PLATE_RATE_LIMIT_PER_MIN", "120")))
    # console accounts, see src/auth.py. The Docker image sets PLATE_REQUIRE_LOGIN=1.
    console_users: str = field(default_factory=lambda: _env("PLATE_CONSOLE_USERS", ""), repr=False)
    require_login: bool = field(default_factory=lambda: _env("PLATE_REQUIRE_LOGIN", "0") not in ("", "0", "false", "no"))
    # site threshold for the CRNN; empty = the calibrated value in the release
    min_confidence: float | None = field(default_factory=lambda: (
        float(_env("PLATE_MIN_CONFIDENCE", "")) if _env("PLATE_MIN_CONFIDENCE", "") else None))
    localizer: str = field(default_factory=lambda: _env("PLATE_LOCALIZER", "locnet"))
    tta: bool = field(default_factory=lambda: _env("PLATE_TTA", "1") not in ("0", "false", "no"))
    retention_days: int = field(default_factory=lambda: int(_env("PLATE_RETENTION_DAYS", "30")))
    audit_retention_days: int = field(default_factory=lambda: int(_env("PLATE_AUDIT_RETENTION_DAYS", "365")))
    store_crops: bool = field(default_factory=lambda: _env("PLATE_STORE_CROPS", "1") not in ("0", "false", "no"))
    max_upload_mb: float = field(default_factory=lambda: float(_env("PLATE_MAX_UPLOAD_MB", "15")))
    max_frames: int = field(default_factory=lambda: int(_env("PLATE_MAX_FRAMES", "16")))
    verify_weights: bool = field(default_factory=lambda: _env("PLATE_VERIFY_WEIGHTS", "1") not in ("0", "false", "no"))
    backend: str = field(default_factory=lambda: _env("PLATE_BACKEND", "onnx"))   # onnx | torch
    threads: int = field(default_factory=lambda: int(_env("PLATE_TORCH_THREADS", "0")))

    def __post_init__(self):
        if self.weights_dir is None:
            object.__setattr__(self, "weights_dir", REPO_ROOT / "weights" / self.country)


def get_settings() -> Settings:
    return Settings()
