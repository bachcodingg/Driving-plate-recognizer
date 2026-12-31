"""Vietnam: province number and series, gap, 4 or 5 digits.

    car        30A-123.45      -> 30A-12345       series: one letter, or two (LD, KT, ...)
    motorbike  29-H1 234.56    -> 29H1-23456      series: letter + digit, or two letters

The gap is part of the key. Without it, the car 29H-112.34 and the older motorbike 29-H1 1234 would
both be 29H11234. The first release is for cars: motorbikes are read as a format, but not drawn for training. D and Đ are different letters and are never merged.

Letters and colours come from a secondary source (docs/expansion_plan.md, source 4). The sizes are
PROVISIONAL: take them from QCVN 08:2024 before training. Red army plates go to review.
"""
from __future__ import annotations

from dataclasses import dataclass

from .base import GAP, Format, GappedProfile, Layout, Style

_L = "ABCDĐEFGHKLMNPRSTUVXYZ"          # no I, J, O, Q, W
_D, _D1 = "0123456789", "123456789"
_CAR = ("long", "short")


def _formats() -> tuple[Format, ...]:
    out = []
    for name, series, layouts in (("car", (_L,), _CAR), ("two letters", (_L, _L), _CAR + ("motorbike",)),
                                  ("motorbike", (_L, _D1), ("motorbike",))):
        for digits in (5, 4):
            out.append(Format(f"{name} {digits}", (_D1, _D) + series + (GAP,) + (_D,) * digits,
                              ("white", "yellow", "blue"), layouts,
                              share=0.0 if name == "motorbike" else 1.0))
    return tuple(out)


@dataclass(frozen=True)
class Vietnam(GappedProfile):
    def normalize(self, text: str) -> str:
        # Eth looks the same as the Vietnamese capital D with stroke but is another code point
        return super().normalize((text or "").replace("\u00d0", "\u0110").replace("\u00f0", "\u0111"))

    def region(self, key: str) -> str | None:
        return key[:2] if self.valid(key) else None

    def rows(self, key: str, layout: Layout) -> list[str]:
        head, _, number = key.partition(GAP)
        if len(number) == 5:
            number = f"{number[:3]}.{number[3:]}"
        if layout.name == "motorbike":
            return [f"{head[:2]}{GAP}{head[2:]}", number]
        return [head, number] if layout.rows == 2 else [f"{head}{GAP}{number}"]

    def css(self, key: str) -> tuple[str, dict[int, str]]:
        return "white", ({len(key) - 3: "."} if self.valid(key) and len(key.partition(GAP)[2]) == 5 else {})


VN = Vietnam(
    code="vn", name="Vietnamese", vocab=tuple(_D + _L + GAP), formats=_formats(),
    layouts=(Layout("long", 520, 110), Layout("short", 330, 165, rows=2), Layout("motorbike", 190, 140, rows=2, share=0.0)),
    styles=(Style("white", (240, 240, 240), (15, 15, 15), 0.8), Style("yellow", (240, 190, 30), (15, 15, 15), 0.15),
            Style("blue", (25, 70, 160), (250, 250, 250), 0.05)),
    aspect_range=(0.7, 9.0), example="30A-123.45",
    key_help="Type the dash before the last 4 or 5 digits, for example 30A-123.45 or 29-H1 234.56.",
)
