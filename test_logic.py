import pandas as pd
import pytest

import logic

ACTUAL = [1, 1, 1, 0, 0, 0]
SCORE = [0.9, 0.6, 0.2, 0.7, 0.3, 0.1]


def test_confusion_counts():
    assert logic.confusion(ACTUAL, SCORE, 0.5) == dict(tp=2, fp=1, fn=1, tn=2)


def test_score_equal_to_threshold_is_flagged():
    assert logic.confusion([1], [0.5], 0.5)["tp"] == 1


def test_metrics_and_cost():
    c = logic.confusion(ACTUAL, SCORE, 0.5)
    m = logic.metrics(c)
    assert m["Accuracy"] == pytest.approx(4 / 6)
    assert m["Precision"] == pytest.approx(2 / 3)
    assert m["Recall"] == pytest.approx(2 / 3)
    assert m["F1 score"] == pytest.approx(2 / 3)
    assert logic.total_cost(c, fp_cost=3, fn_cost=150) == 153


def test_nothing_flagged_does_not_divide_by_zero():
    m = logic.metrics(logic.confusion([0, 0], [0.1, 0.2], 0.9))
    assert m["Precision"] == 0 and m["Recall"] == 0


def test_best_threshold_is_the_cheapest():
    curve = logic.cost_curve(ACTUAL, SCORE, fp_cost=3, fn_cost=150)
    best = logic.best_threshold(curve)
    assert curve.set_index("threshold").loc[best, "cost"] == curve["cost"].min()
    assert best <= 0.2  # misses are expensive, so flag more


def test_samples_are_reproducible():
    a = logic.make_sample("Card fraud")
    b = logic.make_sample("Card fraud")
    assert (a[1] == b[1]).all() and a[0].sum() == 80


def test_clean_upload_accepts_text_labels():
    df = pd.DataFrame({"y": ["yes", "no"], "p": [0.8, 0.1]})
    actual, score = logic.clean_upload(df, "y", "p", "yes")
    assert list(actual) == [1, 0] and list(score) == [0.8, 0.1]


@pytest.mark.parametrize("frame", [
    {"y": [1, 1], "p": [0.1, 0.2]},       # one class only
    {"y": [0, 1], "p": [0.1, 7]},         # score out of range
    {"y": [0, 1], "p": [0.1, "abc"]},     # score not a number
])
def test_clean_upload_rejects_bad_data(frame):
    with pytest.raises(ValueError):
        logic.clean_upload(pd.DataFrame(frame), "y", "p", 1)
