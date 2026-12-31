"""China: blue plates (7 characters) and green new-energy plates (8). The released product.

The class order comes from src/data/charset.py, which the trained models depend on.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..data.charset import ALNUM, LETTERS, PLATE_LEN, PROVINCES, VOCAB
from .base import CountryProfile, Format, Layout, Style

_P, _L, _A = "".join(PROVINCES), "".join(LETTERS), "".join(ALNUM)


@dataclass(frozen=True)
class China(CountryProfile):
    def region(self, key: str) -> str | None:
        return key[0] if self.valid(key) else None

    def css(self, key: str) -> tuple[str, dict[int, str]]:
        return ("green" if len(key) == 8 else ""), ({1: "·"} if len(key) >= 7 else {})

    def rows(self, key: str, layout: Layout) -> list[str]:
        return [f"{key[:2]}·{key[2:]}"]


CN = China(
    code="cn", name="Chinese", vocab=tuple(VOCAB),
    formats=(Format("blue", (_P, _L) + (_A,) * 5, ("blue",), ("standard",)),
             Format("green", (_P, _L) + (_A,) * 6, ("green",), ("new energy",))),
    layouts=(Layout("standard", 440, 140), Layout("new energy", 480, 140)),
    styles=(Style("blue", (23, 71, 166), (255, 255, 255)), Style("green", (150, 225, 170), (17, 24, 39))),
    aspect_range=(1.5, 6.5), example="皖A12345",
    strict_keys=False,               # sites already list plates the reader cannot read, e.g. yellow ones
    default_lengths=(PLATE_LEN,),    # the course model does not say; it reads blue plates only
)
