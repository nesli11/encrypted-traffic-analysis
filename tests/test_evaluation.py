import pytest

from src.evaluation import evaluate

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "mcc"]


def test_perfect_prediction():
    y = [0, 1, 2, 0, 1, 2]
    m = evaluate(y, y)
    for k in METRICS:
        assert m[k] == pytest.approx(1.0)


def test_macro_exposes_majority_guessing():
    # 8 örnek sınıf 0, 2 örnek sınıf 1; model her zaman 0 diyor
    y_true = [0] * 8 + [1] * 2
    y_pred = [0] * 10
    m = evaluate(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.8)      # yüksek görünüyor
    assert m["macro_recall"] == pytest.approx(0.5)  # (1.0 + 0.0) / 2
    assert m["mcc"] == pytest.approx(0.0)           # model hiçbir şey öğrenmemiş