import cv2
import numpy as np

from src.models.hog_svm import HOGExtractor, HOGSVMRecognizer, make_classifier, margins, slot_group
from src.models.segment import binarize, char_images, fixed_slots, segment


def synthetic_plate(text="AB12345"):
    img = np.zeros((48, 160, 3), np.uint8)
    img[:] = (20, 60, 200)
    for k, ch in enumerate(text):
        x = int(round([15.5, 72.5, 151.5, 208.5, 265.5, 322.5, 379.5][k] * 160 / 440))
        cv2.putText(img, ch, (x, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def test_binarize_chars_white():
    bw = binarize(synthetic_plate())
    assert bw.mean() < 127   # mostly background (black)


def test_segment_finds_7_chars():
    seg = segment(synthetic_plate())
    assert len(seg.boxes) == 7
    assert not seg.fallback
    xs = [b[0] for b in seg.boxes]
    assert xs == sorted(xs)


def test_segment_fallback_on_blank_plate():
    blank = np.full((48, 160, 3), (20, 60, 200), np.uint8)
    seg = segment(blank)
    assert seg.fallback and len(seg.boxes) == 7
    assert seg.boxes == fixed_slots(160, *seg.boxes[0][1::2])


def test_char_images_and_hog_dims():
    img = synthetic_plate()
    chars = char_images(img, segment(img))
    assert all(c.shape == (40, 20) for c in chars)
    X = HOGExtractor()(chars)
    assert X.shape == (7, 756)


def test_classifier_margins_and_recognizer_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (20, 10)), rng.normal(5, 1, (20, 10)), rng.normal(-5, 1, (20, 10))])
    y = np.array(["A"] * 20 + ["B"] * 20 + ["C"] * 20)
    clf = make_classifier(C=10, pca_variance=None).fit(X, y)
    pred, m = margins(clf, X)
    assert (pred == y).mean() > 0.95 and (m >= 0).all()

    assert [slot_group(p) for p in range(7)] == ["province", "letter"] + ["alnum"] * 5
    rec = HOGSVMRecognizer(HOGExtractor())
    feats = rec.extractor(char_images(synthetic_plate(), segment(synthetic_plate())))
    labels = list("AB12345")
    for g in ("province", "letter", "alnum"):
        rec.classifiers[g] = make_classifier(pca_variance=None).fit(np.vstack([feats, feats]), labels * 2)
    rec.save(tmp_path / "svm.joblib")
    loaded = HOGSVMRecognizer.load(tmp_path / "svm.joblib")
    res = loaded.predict(synthetic_plate())
    assert len(res.text) == 7 and len(res.char_margins) == 7
    assert loaded.predict_many([synthetic_plate()])[0].text == res.text


def test_hog_orientation_of_vertical_edge():
    from src.models.hog_svm import hog

    img = np.zeros((40, 20), np.uint8)
    img[:, 10:] = 255                   # vertical edge -> horizontal gradient -> 0 deg
    v = hog(img, (5, 5), 9)
    assert v.shape == (756,)
    hist = v.reshape(-1, 4, 9).sum(axis=(0, 1))
    assert hist.argmax() in (0, 8)
    assert np.isfinite(v).all() and v.max() <= 1.0


def _slot_centres(seg):
    return np.array([(b[0] + b[2]) / 2 for b in seg.boxes])


def _true_centres(shift=0.0):
    k = 160 / 440
    return np.array([(x + 22.5) * k + shift for x in [15.5, 72.5, 151.5, 208.5, 265.5, 322.5, 379.5]])


def test_template_follows_a_shifted_plate():
    """Imperfect localization: the characters sit 5 px to the right of the nominal layout."""
    img = np.roll(synthetic_plate("A812345"), 5, axis=1)
    seg = segment(img, method="template")
    assert len(seg.boxes) == 7
    assert np.abs(_slot_centres(seg) - _true_centres(5)).max() < 4


def test_template_keeps_touching_characters_apart():
    """Bold characters that touch their neighbours: projection merges them, the template does not."""
    img = np.zeros((48, 160, 3), np.uint8)
    img[:] = (20, 60, 200)
    for k, ch in enumerate("AB11188"):
        x = int(round([15.5, 72.5, 151.5, 208.5, 265.5, 322.5, 379.5][k] * 160 / 440)) - 2
        cv2.putText(img, ch, (x, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (255, 255, 255), 4, cv2.LINE_AA)
    seg = segment(img, method="template")
    assert np.abs(_slot_centres(seg) - _true_centres()).max() < 4


def test_projection_method_still_available():
    seg = segment(synthetic_plate(), method="projection")
    assert len(seg.boxes) == 7 and not seg.fallback
