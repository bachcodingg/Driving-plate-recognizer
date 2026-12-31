"""Germany: town code, gap, 1 or 2 letters, 1 to 4 digits, optional E (electric) or H (historic).

The gap is part of the key: B-AB123 (Berlin) and BA-B123 (Bamberg) are two different cars.
Sizes and the limit of 8 characters: FZV 2023, Anlage 4. Not covered, so they go to review: plates of
authorities, the army and diplomats (no letter group), seasonal and red dealer plates.
"""
from __future__ import annotations

from dataclasses import dataclass

from .base import GAP, Format, GappedProfile, Layout, Style

_AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_TOWN = _AZ + "ÄÖÜ"
_D, _D1 = "0123456789", "123456789"


def _formats() -> tuple[Format, ...]:
    out = []
    for town in (1, 2, 3):
        for letters in (1, 2):
            for digits in (1, 2, 3, 4):
                for suffix in ("", "E", "H"):
                    if town + letters + digits + len(suffix) > 8:
                        continue
                    slots = (_TOWN,) * town + (GAP,) + (_AZ,) * letters + (_D1,) + (_D,) * (digits - 1)
                    out.append(Format(f"{town}-{letters}-{digits}{suffix}", slots + ((suffix,) if suffix else ()),
                                      ("white",), ("one row", "two rows"), share=0.1 if suffix else 1.0))
    return tuple(out)


@dataclass(frozen=True)
class Germany(GappedProfile):
    def region(self, key: str) -> str | None:
        return key.split(GAP)[0] if self.valid(key) else None

    def rows(self, key: str, layout: Layout) -> list[str]:
        town, _, rest = key.partition(GAP)
        n = next((i for i, c in enumerate(rest) if c.isdigit()), len(rest))
        rest = f"{rest[:n]} {rest[n:]}"
        return [town, rest] if layout.rows == 2 else [f"{town}{GAP}{rest}"]

    def css(self, key: str) -> tuple[str, dict[int, str]]:
        n = next((i for i, c in enumerate(key) if c.isdigit()), 0)
        return "white", ({n - 1: " "} if n else {})


DE = Germany(
    code="de", name="German", vocab=tuple(_TOWN + _D + GAP), formats=_formats(),
    layouts=(Layout("one row", 520, 110, share=0.85), Layout("two rows", 340, 200, rows=2, share=0.15)),
    styles=(Style("white", (245, 245, 245), (15, 15, 15)),),
    aspect_range=(0.9, 9.0), example="B-AB 1234",
    key_help="Type the gap after the town code, for example B-AB 1234.",
)
