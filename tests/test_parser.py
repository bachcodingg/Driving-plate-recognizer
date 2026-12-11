import numpy as np
import pytest

from src.data.ccpd_parser import indices_to_text, parse_ccpd_name, try_parse
from src.data.charset import (
    CHAR_TO_ID, NUM_CLASSES, VOCAB, allowed_ids, decode_ids, encode, is_valid_plate,
)

NAME = "ccpd_base/025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg"


def test_parse_fields():
    rec = parse_ccpd_name(NAME)
    assert rec.area == 25.0
    assert (rec.tilt_h, rec.tilt_v) == (95, 113)
    assert rec.bbox == (154, 383, 386, 473)
    assert rec.brightness == 37 and rec.blur == 15
    assert rec.char_indices == (0, 0, 22, 27, 27, 33, 16)
    assert rec.subset == "ccpd_base"


def test_text_mapping():
    rec = parse_ccpd_name(NAME)
    assert rec.text == "皖AY339S"
    assert is_valid_plate(rec.text)
    assert not rec.has_placeholder


def test_corner_order_is_tl_tr_br_bl():
    rec = parse_ccpd_name(NAME)
    expected = np.array([[154, 383], [363, 402], [386, 473], [177, 454]], dtype=np.float32)
    np.testing.assert_array_equal(rec.corners, expected)
    # top edge is above bottom edge, left edge left of right edge
    tl, tr, br, bl = rec.corners
    assert tl[1] < bl[1] and tr[1] < br[1]
    assert tl[0] < tr[0] and bl[0] < br[0]


def test_green_plate_has_8_chars():
    name = "ccpd_green/x/0136360677083-95_103-255&434_432&512-432&512_268&494_255&434_424&449-0_0_3_25_24_29_30_24-161-14.jpg"
    rec = parse_ccpd_name(name)
    assert len(rec.text) == 8
    assert is_valid_plate(rec.text, length=8)


def test_placeholder_detected():
    assert "O" in indices_to_text([0, 24, 34, 0, 0, 0, 0])
    name = "a/1-1_1-1&1_2&2-2&2_1&2_1&1_2&1-0_24_0_0_0_0_0-1-1.jpg"
    assert parse_ccpd_name(name).has_placeholder


@pytest.mark.parametrize("bad", ["foo.jpg", "ccpd_np/1.jpg", "a-b-c-d-e-f-g.jpg"])
def test_malformed_names(bad):
    with pytest.raises(ValueError):
        parse_ccpd_name(bad)
    assert try_parse(bad) is None


def test_vocab_roundtrip_and_grammar():
    assert NUM_CLASSES == len(VOCAB) + 1 == 68
    assert len(set(VOCAB)) == len(VOCAB)
    text = "沪B12345"
    assert decode_ids(encode(text)) == text
    assert CHAR_TO_ID["沪"] in allowed_ids(0)
    assert CHAR_TO_ID["B"] in allowed_ids(1) and CHAR_TO_ID["1"] not in allowed_ids(1)
    assert CHAR_TO_ID["1"] in allowed_ids(5)
    assert not is_valid_plate("AB12345")
    assert not is_valid_plate("沪112345")
    assert not is_valid_plate("沪B1234")
