"""USA: the state is part of the plate's identity, because two states can issue the same number.

Key: CA:7ABC123. The colon is required, since "CA 1234" could also be a number without a state. The
recognizer reads the number only; until a state classifier exists, every read lacks its state and
goes to review.

Number formats differ by state and vanity plates are free text, so 2 to 8 letters or digits are
accepted. Plate size: secondary source (docs/expansion_plan.md, source 3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import CountryProfile, Format, Layout, Style, strip_separators

_AZ, _D = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"
STATES = tuple("AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY "
               "NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split())
_COMMON = ("DLLLDDD", "LLLDDDD", "LLLDDD", "LLDDDDD", "DDDLLL")   # L = letter, D = digit; for synthetic plates


@dataclass(frozen=True)
class UnitedStates(CountryProfile):
    def normalize(self, text: str) -> str:
        state, colon, number = (text or "").partition(":")
        return strip_separators(state) + (":" + strip_separators(number) if colon else "")

    def valid(self, text: str) -> bool:
        state, _, number = self.normalize(text).partition(":")
        return state in STATES and any(f.matches(number) for f in self.formats)

    def confusable(self, a: str, b: str) -> bool:
        """The same number in another state, or a read whose state is unknown."""
        return a != b and a.rpartition(":")[2] == b.rpartition(":")[2]

    def region(self, key: str) -> str | None:
        return key[:2] if self.valid(key) else None

    def rows(self, key: str, layout: Layout) -> list[str]:
        return [key.rpartition(":")[2]]

    def sample(self, rng: np.random.Generator) -> tuple[str, Format]:
        pattern = str(rng.choice(_COMMON))
        number = "".join(str(rng.choice(list(_AZ if c == "L" else _D))) for c in pattern)
        return f"{rng.choice(STATES)}:{number}", next(f for f in self.formats if f.matches(number))


US = UnitedStates(
    code="us", name="US", vocab=tuple(_AZ + _D),
    formats=tuple(Format(f"{n} characters", (_AZ + _D,) * n, ("white", "blue", "yellow"), ("standard",))
                  for n in range(2, 9)),
    layouts=(Layout("standard", 300, 150),),
    styles=(Style("white", (240, 240, 240), (25, 40, 110), 0.7), Style("blue", (190, 215, 240), (20, 30, 60), 0.2),
            Style("yellow", (240, 205, 80), (25, 25, 60), 0.1)),
    aspect_range=(1.0, 4.2), example="CA:7ABC123",
    key_help="Type the state, a colon and the number, for example CA:7ABC123.",
)
