"""Character tables for CCPD plates and the recognizer vocabulary.

The index tables (PROVINCES_CCPD, ALPHABETS_CCPD, ADS_CCPD) are copied from the CCPD README:
the 7 numbers in a CCPD file name index into them (position 1 -> provinces, position 2 ->
alphabets, positions 3..7 -> ads). The trailing "O" in each table is CCPD's placeholder for
"no character"; plates containing it are dropped when the split is built.

The recognizer vocabulary removes the placeholder and is ordered provinces | letters | digits.
Index 0 is reserved for the CTC blank, so class id = vocab index + 1.
"""
from __future__ import annotations

PROVINCES_CCPD = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽", "赣",
    "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
    "新", "警", "学", "O",
]
ALPHABETS_CCPD = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "O",
]
ADS_CCPD = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "O",
]
PLACEHOLDER = "O"

PROVINCES = PROVINCES_CCPD[:-1]                     # 33 symbols
LETTERS = ALPHABETS_CCPD[:-1]                       # 24 symbols (no I, no O)
DIGITS = [str(d) for d in range(10)]                # 10 symbols
ALNUM = LETTERS + DIGITS                            # 34 symbols

VOCAB = PROVINCES + LETTERS + DIGITS                # 67 symbols
BLANK = 0
NUM_CLASSES = len(VOCAB) + 1                        # + CTC blank
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(VOCAB)}
ID_TO_CHAR = {i + 1: c for i, c in enumerate(VOCAB)}

PLATE_LEN = 7          # standard blue plate
GREEN_PLATE_LEN = 8    # new-energy plate (CCPD-Green, OOD only)

PROVINCE_IDS = frozenset(CHAR_TO_ID[c] for c in PROVINCES)
LETTER_IDS = frozenset(CHAR_TO_ID[c] for c in LETTERS)
ALNUM_IDS = frozenset(CHAR_TO_ID[c] for c in ALNUM)


def allowed_ids(position: int) -> frozenset[int]:
    """Class ids allowed at a plate position under the plate grammar (0-based)."""
    if position == 0:
        return PROVINCE_IDS
    if position == 1:
        return LETTER_IDS
    return ALNUM_IDS


def is_valid_plate(text: str, length: int = PLATE_LEN) -> bool:
    """True if `text` follows the grammar: province, letter, then letters or digits."""
    if len(text) != length:
        return False
    return all(CHAR_TO_ID.get(ch, -1) in allowed_ids(i) for i, ch in enumerate(text))


def encode(text: str) -> list[int]:
    """Plate string -> class ids (1-based, 0 is blank)."""
    return [CHAR_TO_ID[c] for c in text]


def decode_ids(ids) -> str:
    return "".join(ID_TO_CHAR[int(i)] for i in ids if int(i) != BLANK)
