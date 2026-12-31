"""What the rest of the code needs to know about a country's plates.

A `CountryProfile` holds the characters, the plate formats, the sizes and colours, and the two
functions that turn text into a *key* and back. The key is the exact string that is stored in the
allowlist and the event log and compared at the gate, so it must keep everything that tells two cars
apart. Where dropping a separator would merge two different plates, the key keeps it (`GappedProfile`).

A format is a list of slots, one string of allowed characters per position. The same formats drive
validation, the grammar of the CTC beam search and the synthetic plate generator.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

BLANK = 0            # CTC blank, shared by all countries; class id = vocab index + 1
GAP = "-"            # the separator that belongs to the key in Germany and Vietnam

SEPARATORS = r"\s·•\-_."
_SEPARATORS = re.compile(f"[{SEPARATORS}]+")


def strip_separators(text: str) -> str:
    """Upper-case and drop the separators people type (spaces, the middle dot, dashes)."""
    return _SEPARATORS.sub("", text or "").upper()


@dataclass(frozen=True)
class Format:
    """One plate format. `slots`: allowed characters per position of the text the recognizer reads."""
    name: str
    slots: tuple[str, ...]
    styles: tuple[str, ...]           # names of the Style entries it is printed in
    layouts: tuple[str, ...]          # names of the Layout entries it is printed on
    share: float = 1.0                # how often the synthetic generator uses it

    def matches(self, text: str) -> bool:
        return len(text) == len(self.slots) and all(c in s for c, s in zip(text, self.slots))


@dataclass(frozen=True)
class Layout:
    name: str
    width_mm: int
    height_mm: int
    rows: int = 1
    share: float = 1.0                # how often the synthetic generator uses it

    @property
    def aspect(self) -> float:
        return self.width_mm / self.height_mm


@dataclass(frozen=True)
class Style:
    name: str
    background: tuple[int, int, int]  # RGB
    ink: tuple[int, int, int]
    share: float = 1.0                # how often the synthetic generator uses it


class Grammar:
    """Which class may follow a prefix, and which prefixes are complete plates."""

    def __init__(self, patterns: list[tuple[frozenset[int], ...]]):
        self.patterns = patterns
        self.max_len = max(map(len, patterns))
        self.allowed = lru_cache(maxsize=20000)(self._allowed)
        self.complete = lru_cache(maxsize=20000)(self._complete)

    def _allowed(self, prefix: tuple[int, ...]) -> frozenset[int]:
        n = len(prefix)
        return frozenset().union(*(p[n] for p in self.patterns
                                   if len(p) > n and all(c in s for c, s in zip(prefix, p))))

    def _complete(self, prefix: tuple[int, ...]) -> bool:
        return any(len(p) == len(prefix) and all(c in s for c, s in zip(prefix, p)) for p in self.patterns)


@dataclass(frozen=True)
class CountryProfile:
    code: str                         # ISO 3166 code in lower case, e.g. "de"
    name: str
    vocab: tuple[str, ...]            # characters the recognizer reads, in class order
    formats: tuple[Format, ...]
    layouts: tuple[Layout, ...]
    styles: tuple[Style, ...]
    aspect_range: tuple[float, float]  # width / height of a believable plate region
    example: str                      # shown as a hint in the console
    key_help: str = ""                # how to type a plate; shown when a typed plate is refused
    strict_keys: bool = True          # refuse allowlist entries that no read could ever match
    default_lengths: tuple[int, ...] | None = None   # for checkpoints that do not say which lengths they read
    char_to_id: dict = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "char_to_id", {c: i + 1 for i, c in enumerate(self.vocab)})

    # ------------------------------------------------------------------ recognizer classes
    @property
    def num_classes(self) -> int:
        return len(self.vocab) + 1

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id[c] for c in text]

    def decode_ids(self, ids) -> str:
        return "".join(self.vocab[int(i) - 1] for i in ids if int(i) != BLANK)

    def grammar(self, lengths: tuple[int, ...] | None = None) -> Grammar:
        """Grammar of the text the recognizer reads, optionally only for some plate lengths."""
        return _grammar(self.code, tuple(lengths) if lengths else None)

    # ------------------------------------------------------------------ keys
    def normalize(self, text: str) -> str:
        """Typed or recognized text -> key. Text that is not a plate comes back stripped, never as a guess."""
        return strip_separators(text)

    def valid(self, text: str) -> bool:
        key = self.normalize(text)
        return any(f.matches(key) for f in self.formats)

    def loose(self, text: str) -> str:
        """The bare characters. Two different keys with the same loose form are easy to confuse."""
        return strip_separators(text).replace(":", "")

    def confusable(self, a: str, b: str) -> bool:
        return a != b and self.loose(a) == self.loose(b)

    def region(self, key: str) -> str | None:
        """Province, town or state of a valid key."""
        return None

    def check_key(self, text: str) -> str:
        """Key for the allowlist. Raises ValueError where an entry could never match a read."""
        key = self.normalize(text)
        if not key:
            raise ValueError("empty plate")
        if self.strict_keys and not self.valid(key):
            raise ValueError(f"'{key}' is not a {self.name} plate. {self.key_help}".strip())
        return key

    # ------------------------------------------------------------------ appearance
    def rows(self, key: str, layout: Layout) -> list[str]:
        """The text as printed, one string per row."""
        return [key]

    def css(self, key: str) -> tuple[str, dict[int, str]]:
        """Console drawing: CSS class of the plate, and separators to show after a character index."""
        return "white", {}

    def layout_for(self, aspect: float) -> Layout:
        """The layout whose width / height is closest to what was found in the photo."""
        return min(self.layouts, key=lambda lay: abs(np.log(max(aspect, 1e-3) / lay.aspect)))

    def sample(self, rng: np.random.Generator) -> tuple[str, Format]:
        """A random valid key and its format, for synthetic plates."""
        f = pick(self.formats, rng)
        return "".join(str(rng.choice(list(s))) for s in f.slots), f


def pick(options, rng: np.random.Generator):
    """One of the options, weighted by their `share`."""
    share = np.array([o.share for o in options])
    return options[int(rng.choice(len(options), p=share / share.sum()))]


@dataclass(frozen=True)
class GappedProfile(CountryProfile):
    """Plates on which the position of one gap tells two cars apart, so the key keeps it.

    A key is accepted only if exactly one typed separator can be the gap. Text without a gap is never
    completed by guessing: it stays invalid, so a read goes to review and a typed entry is refused.
    """

    def normalize(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text or "").upper()
        bare, gaps = "", set()
        for c in text:
            if _SEPARATORS.fullmatch(c):
                gaps.add(len(bare))
            else:
                bare += c
        keys = [k for k in (bare[:i] + GAP + bare[i:] for i in sorted(gaps)) if any(f.matches(k) for f in self.formats)]
        return keys[0] if len(keys) == 1 else bare


@lru_cache(maxsize=32)
def _grammar(code: str, lengths: tuple[int, ...] | None) -> Grammar:
    from . import get_profile

    p = get_profile(code)
    patterns = [tuple(frozenset(p.char_to_id[c] for c in s) for s in f.slots)
                for f in p.formats if lengths is None or len(f.slots) in lengths]
    if not patterns:
        raise ValueError(f"no {p.name} plate format has length {lengths}")
    return Grammar(patterns)
