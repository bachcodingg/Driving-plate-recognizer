"""Country profiles: keys must keep two different cars apart."""
import numpy as np
import pytest

from src.countries import CN, DE, PROFILES, US, VN, get_profile
from src.data import charset


@pytest.mark.parametrize("p", PROFILES.values(), ids=lambda p: p.code)
def test_profile_is_consistent(p):
    assert len(set(p.vocab)) == len(p.vocab)
    assert p.valid(p.example), p.example
    lo, hi = p.aspect_range
    assert all(lo < lay.aspect < hi for lay in p.layouts)
    names = {lay.name for lay in p.layouts}, {s.name for s in p.styles}
    assert all(set(f.layouts) <= names[0] and set(f.styles) <= names[1] for f in p.formats)
    g, rng = p.grammar(), np.random.default_rng(0)
    for _ in range(200):
        key, _fmt = p.sample(rng)
        assert p.valid(key) and p.normalize(key) == key and p.check_key(key) == key and p.region(key)
        ids = tuple(p.encode(key.rpartition(":")[2]))           # what the recognizer reads: no US state
        assert p.decode_ids(ids) == key.rpartition(":")[2]
        assert g.complete(ids) and all(c in g.allowed(ids[:i]) for i, c in enumerate(ids))


def test_get_profile():
    assert get_profile() is CN and get_profile(" DE ") is DE and get_profile(VN) is VN
    with pytest.raises(ValueError, match="unknown country"):
        get_profile("fr")


def test_china_keeps_the_released_classes_and_rules():
    assert list(CN.vocab) == charset.VOCAB and CN.num_classes == charset.NUM_CLASSES == 68
    assert CN.encode("皖A12345") == charset.encode("皖A12345")
    g = CN.grammar((7,))
    assert g.max_len == 7 and CN.grammar().max_len == 8
    prefix = ()
    for i, c in enumerate(CN.encode("皖A12345")):
        assert g.allowed(prefix) == charset.allowed_ids(i)
        prefix += (c,)
    assert g.complete(prefix) and not CN.grammar((8,)).complete(prefix)
    assert CN.check_key("京A1234学") == "京A1234学"               # unreadable plates may stay on the list


def test_german_gap_is_part_of_the_key():
    berlin = [DE.normalize(t) for t in ("B-AB 123", "b ab 123", "B-AB-123", "B·AB123")]
    assert set(berlin) == {"B-AB123"} and DE.normalize("BA-B 123") == "BA-B123"
    assert DE.region("B-AB123") == "B" and DE.region("BA-B123") == "BA"
    assert DE.confusable("B-AB123", "BA-B123") and not DE.confusable("B-AB123", "B-AB123")
    for unclear in ("BAB123", "BAB 123", "B A B 123"):          # no gap, or two possible gaps: never guess
        assert not DE.valid(unclear), unclear
        with pytest.raises(ValueError, match="Type the gap"):
            DE.check_key(unclear)
    assert DE.valid("TÖL-A 1H") and DE.normalize("to\u0308l-a 1h") == "TÖL-A1H"
    assert DE.valid("M-AB 1234E") and not DE.valid("MIL-AB 1234")    # at most 8 characters
    assert not DE.valid("B-AB 0123") and not DE.valid("B-1234")


def test_vietnamese_car_and_motorbike_stay_apart():
    assert VN.normalize("30A-123.45") == VN.normalize("30a 12345") == "30A-12345"
    assert VN.normalize("29-H1 234.56") == "29H1-23456"
    car, bike = VN.normalize("29H-112.34"), VN.normalize("29-H1 1234")
    assert (car, bike) == ("29H-11234", "29H1-1234") and VN.confusable(car, bike)
    assert not VN.valid("29H11234")
    assert VN.normalize("30Đ-123.45") != VN.normalize("30D-123.45")
    assert VN.normalize("30\u00d0-123.45") == VN.normalize("30đ-123.45") == "30\u0110-12345"
    assert not VN.valid("30W-123.45") and VN.valid("51LD-123.45")


def test_us_state_is_part_of_the_key():
    assert US.normalize("ca: 7abc-123") == "CA:7ABC123" and US.region("CA:7ABC123") == "CA"
    assert US.confusable("CA:7ABC123", "NV:7ABC123") and US.confusable("7ABC123", "CA:7ABC123")
    for text in ("7ABC123", "CA 1234", "XX:7ABC123", "CA:"):    # state missing, unclear or unknown
        assert not US.valid(text), text
