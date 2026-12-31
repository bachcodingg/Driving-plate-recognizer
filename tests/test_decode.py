import numpy as np
import pytest

from src.data.charset import BLANK, CHAR_TO_ID, NUM_CLASSES, encode, is_valid_plate
from src.models.decode import (
    beam_decode, beam_ids, char_probs, decode_batch, forced_align, greedy_decode, greedy_ids, multihead_decode,
)


def frames_for(path, p=0.9):
    """Log-probs where each frame puts mass p on the given class id."""
    lp = np.full((len(path), NUM_CLASSES), (1 - p) / (NUM_CLASSES - 1))
    for t, c in enumerate(path):
        lp[t, c] = p
    return np.log(lp)


def path_for(text, blanks=2):
    out = []
    for ch in text:
        out += [CHAR_TO_ID[ch]] * 2 + [BLANK] * blanks
    return out


def test_greedy_collapses_repeats_and_blanks():
    lp = frames_for(path_for("皖AY339S"))
    assert greedy_decode(lp).text == "皖AY339S"


def test_repeated_char_needs_blank():
    a, b = CHAR_TO_ID["3"], CHAR_TO_ID["3"]
    assert len(greedy_ids(frames_for([a, a, b]))) == 1
    assert len(greedy_ids(frames_for([a, BLANK, b]))) == 2


def test_beam_matches_greedy_on_clean_input():
    lp = frames_for(path_for("沪B12345"))
    assert beam_decode(lp).text == "沪B12345"


def test_beam_enforces_grammar():
    # greedy reads a digit at position 2 ("沪812345"), which the grammar forbids;
    # beam search must pick the best letter there instead (B is second most likely)
    path = path_for("沪812345")
    lp = np.exp(frames_for(path, p=0.6))
    t = path.index(CHAR_TO_ID["8"])
    for tt in (t, t + 1):
        lp[tt, CHAR_TO_ID["B"]] = 0.35
    lp = np.log(lp / lp.sum(axis=1, keepdims=True))
    assert not is_valid_plate(greedy_decode(lp).text)
    out = beam_decode(lp)
    assert out.text == "沪B12345" and is_valid_plate(out.text)


def test_beam_returns_none_if_no_complete_plate():
    lp = frames_for(path_for("沪B12"))
    assert beam_ids(lp, 5) is None
    # falls back to greedy
    assert beam_decode(lp).text == "沪B12"


def test_forced_align_and_confidence():
    text = "皖AY339S"
    lp = frames_for(path_for(text), p=0.9)
    ids = encode(text)
    frames = forced_align(lp, ids)
    assert len(frames) == 7 and frames == sorted(frames)
    probs = char_probs(lp, ids)
    assert all(p == pytest.approx(0.9) for p in probs)
    assert greedy_decode(lp).confidence == pytest.approx(0.9 ** 7)


def test_multihead_decode_masks_grammar():
    lp = np.log(np.full((7, NUM_CLASSES), 1.0 / NUM_CLASSES))
    lp[0, CHAR_TO_ID["A"]] = 0.0   # letter at province slot must be ignored
    lp[0, CHAR_TO_ID["京"]] = -0.5
    out = multihead_decode(lp)
    assert out.text[0] == "京"


def test_decode_batch_methods():
    lp = np.stack([frames_for(path_for("沪B12345"))] * 2)
    for method in ("greedy", "beam"):
        assert [d.text for d in decode_batch(lp, method)] == ["沪B12345"] * 2


def test_beam_reads_the_german_gap():
    from src.countries import DE

    def lp_for(text, p=0.9):
        path = [c for ch in text for c in (DE.char_to_id[ch], BLANK)] + [BLANK] * 4
        lp = np.full((len(path), DE.num_classes), (1 - p) / (DE.num_classes - 1))
        lp[np.arange(len(path)), path] = p
        return lp

    for text in ("B-AB1234", "BA-B123", "TÖL-A1H"):
        out = beam_decode(np.log(lp_for(text)), profile=DE)
        assert out.text == text and len(out.char_probs) == len(text)      # the gap has its own confidence
    # a missing gap is no valid plate: greedy fallback, and the gate sends it to review
    assert not DE.valid(beam_decode(np.log(lp_for("BAB123", 0.9999)), profile=DE).text)
