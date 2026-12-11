from src.train.common import EarlyStopping


def test_early_stopping_scalar():
    s = EarlyStopping(patience=2)
    assert s.step(0.5) and not s.step(0.4) and not s.stop
    assert not s.step(0.5) and s.stop


def test_early_stopping_breaks_ties_with_loss():
    # CTC plateau: accuracy stays 0 while loss falls -> each epoch is still an improvement
    s = EarlyStopping(patience=2)
    for loss in (16.0, 4.6, 4.1, 3.9, 3.8):
        assert s.step((0.0, -loss))
    assert not s.stop
    assert not s.step((0.0, -3.85)) and not s.step((0.0, -3.9)) and s.stop
