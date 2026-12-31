import numpy as np

from src.gate import (ACCEPT, DENY, OPEN, REVIEW, decide, edit_distance, normalize_plate, parse_allowlist,
                      plausible_quad, valid_format)


def test_normalize_and_parse_allowlist():
    assert normalize_plate(" 皖a·123-45 ") == "皖A12345"
    raw = "皖A12345\n皖B 99999, 皖C11111  # visitor\n\n# comment only\n"
    assert parse_allowlist(raw) == {"皖A12345", "皖B99999", "皖C11111"}


def test_edit_distance():
    assert edit_distance("皖A12345", "皖A12345") == 0
    assert edit_distance("皖A12345", "皖A12845") == 1
    assert edit_distance("皖A1234", "皖A12345") == 1
    assert edit_distance("", "abc") == 3


def test_decide_paths():
    allow = {"皖A12345"}
    assert decide("皖A12345", True, allow).action == OPEN
    assert decide("皖A12345", True, set()).action == ACCEPT
    assert decide("皖B77777", True, allow).action == DENY
    near = decide("皖A12845", True, allow)
    assert near.action == REVIEW and near.match == "皖A12345"
    assert decide("皖A12345", False, allow).action == REVIEW
    assert decide("皖A12345", None, allow).action == REVIEW
    assert decide("", True, allow).action == REVIEW
    assert decide("皖A12345", True, allow, plausible=False).action == REVIEW
    assert decide("皖UYN", True, set()).action == REVIEW          # too short: never auto-accepted


def test_valid_format():
    assert valid_format("皖A12345") and valid_format("皖AD12345")   # blue 7, green 8
    assert not valid_format("皖UYN") and not valid_format("A12345B")
    assert not valid_format("皖AI2345")                             # I is never used on plates


def test_plausible_quad():
    shape = (720, 1160, 3)
    good = np.array([[400, 500], [700, 500], [700, 596], [400, 596]], float)  # 300 x 96, aspect 3.1
    assert plausible_quad(good, shape)[0]
    square = np.array([[400, 500], [500, 500], [500, 600], [400, 600]], float)
    assert not plausible_quad(square, shape)[0]
    tiny = np.array([[400, 500], [430, 500], [430, 510], [400, 510]], float)
    assert not plausible_quad(tiny, shape)[0]


def test_confusable_plates_go_to_review():
    from src.countries import DE, US, VN

    d = decide("BA-B 123", True, {"B-AB123"}, profile=DE)
    assert d.action == REVIEW and d.match == "B-AB123"
    assert decide("B-AB 123", True, {"B-AB123"}, profile=DE).action == OPEN
    assert decide("BAB123", True, {"B-AB123"}, profile=DE).action == REVIEW          # gap not read
    assert decide("M-XY 77", True, {"B-AB123"}, profile=DE).action == DENY
    assert decide("NV:7ABC123", True, {"CA:7ABC123"}, profile=US).action == REVIEW   # other state
    assert decide("7ABC123", True, {"CA:7ABC123"}, profile=US).action == REVIEW      # state unknown
    assert decide("29-H1 1234", True, {"29H-11234"}, profile=VN).action == REVIEW    # motorbike, not the car
    assert decide("30Đ-123.45", True, {"30D-12345"}, profile=VN).action == REVIEW


def test_plausible_quad_uses_the_country_sizes():
    from src.countries import DE, VN

    shape = (720, 1160, 3)
    bike = np.array([[400, 400], [590, 400], [590, 540], [400, 540]], float)          # 190 x 140
    assert not plausible_quad(bike, shape)[0] and plausible_quad(bike, shape, VN)[0]
    long = np.array([[100, 400], [800, 400], [800, 500], [100, 500]], float)          # aspect 7, seen at an angle
    assert not plausible_quad(long, shape)[0] and plausible_quad(long, shape, DE)[0]
