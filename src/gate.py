"""Gate decision layer: turns a plate reading into what the barrier should do.

The recognizer answers "what does the plate say, and how sure are we" (Reading.accept comes from the
threshold frozen on validation). A parking gate also needs "is this car allowed in". This module
keeps that business rule separate from the models, so it can be tested and changed on its own.

Decisions:
  OPEN    read accepted and the plate is on the allowlist
  ACCEPT  read accepted and no allowlist is configured (log only, e.g. pay-on-exit car parks)
  DENY    read accepted but the plate is not registered
  REVIEW  low confidence, no calibrated threshold, a string that is not a valid plate, an implausible
          plate region, or a near match to a registered plate (one character off, or the same
          characters with another gap or US state): a person decides

What a valid plate is and how it is written down comes from the site's country profile.
"""
from __future__ import annotations

from dataclasses import dataclass

from .countries import DEFAULT, CountryProfile

OPEN, ACCEPT, DENY, REVIEW = "OPEN", "ACCEPT", "DENY", "REVIEW"


def normalize_plate(text: str, profile: CountryProfile = DEFAULT) -> str:
    """The key of a typed or recognized plate, see src/countries/base.py."""
    return profile.normalize(text)


def parse_allowlist(raw: str, profile: CountryProfile = DEFAULT) -> set[str]:
    """One plate per line or comma separated; blank lines and '#' comments are ignored."""
    plates = set()
    for line in (raw or "").splitlines():
        line = line.split("#", 1)[0]
        for item in line.split(","):
            p = profile.normalize(item)
            if p:
                plates.add(p)
    return plates


def valid_format(plate: str, profile: CountryProfile = DEFAULT) -> bool:
    return profile.valid(plate)


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insert, delete, substitute all cost 1)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def nearest(plate: str, allowlist: set[str]) -> tuple[str | None, int]:
    best, dist = None, 10**9
    for p in sorted(allowlist):
        d = edit_distance(plate, p)
        if d < dist:
            best, dist = p, d
    return best, dist


@dataclass
class GateDecision:
    action: str
    reason: str
    plate: str
    match: str | None = None


def decide(text: str | None, accept: bool | None, allowlist: set[str] | None = None,
           plausible: bool = True, profile: CountryProfile = DEFAULT) -> GateDecision:
    plate = profile.normalize(text or "")
    if not plate:
        return GateDecision(REVIEW, "No plate could be read", plate)
    if not profile.valid(plate):
        return GateDecision(REVIEW, f"'{plate}' is not a valid plate format", plate)
    if not plausible:
        return GateDecision(REVIEW, "The detected region does not look like a plate", plate)
    if accept is None:
        return GateDecision(REVIEW, "No calibrated threshold: run the validation step", plate)
    if not accept:
        return GateDecision(REVIEW, "Confidence below the accept threshold", plate)
    if not allowlist:
        return GateDecision(ACCEPT, "Read accepted (no allowlist configured)", plate)
    if plate in allowlist:
        return GateDecision(OPEN, "Registered plate", plate, plate)
    near, dist = nearest(plate, allowlist)
    if dist == 1:
        return GateDecision(REVIEW, f"One character away from registered plate {near}", plate, near)
    for p in sorted(allowlist):
        if profile.confusable(plate, p):
            return GateDecision(REVIEW, f"Same characters as registered plate {p}, but not the same plate", plate, p)
    return GateDecision(DENY, "Plate is not registered", plate)


def plausible_quad(corners, image_shape, profile: CountryProfile = DEFAULT) -> tuple[bool, str]:
    """Cheap sanity check on a predicted plate quadrilateral (LocNet always returns four corners,
    even when there is no plate). The believable shapes come from the country's plate sizes."""
    import numpy as np

    c = np.asarray(corners, dtype=float)
    h, w = image_shape[:2]
    # corner order (src/data/warp.py): top-left, top-right, bottom-right, bottom-left
    width = (np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])) / 2
    height = (np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[2] - c[1])) / 2
    if height < 1 or width < 1:
        return False, "degenerate region"
    aspect = width / height
    area = 0.5 * abs(np.dot(c[:, 0], np.roll(c[:, 1], 1)) - np.dot(c[:, 1], np.roll(c[:, 0], 1)))
    lo, hi = profile.aspect_range
    if not lo <= aspect <= hi:
        sizes = " or ".join(dict.fromkeys(f"{lay.aspect:.1f}" for lay in profile.layouts))
        return False, f"aspect ratio {aspect:.1f} (a plate is about {sizes})"
    if area < 0.0005 * w * h:
        return False, "region is too small to read reliably"
    if width < 60:
        return False, f"plate is only {width:.0f} px wide; move the camera closer"
    return True, ""
