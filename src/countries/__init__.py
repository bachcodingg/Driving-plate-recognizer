"""Country profiles: everything that differs between countries sits here, see base.py.

A site reads the plates of one country, set with PLATE_COUNTRY. Only China has a trained release so
far; the other profiles carry the rules, the storage and the synthetic data that training needs.
"""
from __future__ import annotations

from .base import BLANK, GAP, CountryProfile, Format, Grammar, Layout, Style, strip_separators
from .cn import CN
from .de import DE
from .us import US
from .vn import VN

PROFILES: dict[str, CountryProfile] = {p.code: p for p in (CN, DE, VN, US)}
DEFAULT = CN


def get_profile(code: str | CountryProfile | None = None) -> CountryProfile:
    if isinstance(code, CountryProfile):
        return code
    key = (code or DEFAULT.code).strip().lower()
    if key not in PROFILES:
        raise ValueError(f"unknown country '{code}': use one of {', '.join(PROFILES)}")
    return PROFILES[key]


__all__ = ["BLANK", "CN", "DE", "DEFAULT", "GAP", "PROFILES", "US", "VN", "CountryProfile", "Format", "Grammar",
           "Layout", "Style", "get_profile", "strip_separators"]
