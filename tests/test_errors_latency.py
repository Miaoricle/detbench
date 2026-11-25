import itertools

import pytest

from detbench.errors import analyse
from detbench.latency import measure, percentile

GT = {
    "images": [{"id": 1}, {"id": 2}],
    "annotations": [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 100]},
        {"image_id": 1, "category_id": 2, "bbox": [200, 200, 100, 100]},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 50, 50]},
    ],
    "categories": [{"id": 1, "name": "crack"}, {"id": 2, "name": "pothole"}],
}


def det(img, cat, bbox, score=0.9):
    return {"image_id": img, "category_id": cat, "bbox": bbox, "score": score}


def test_each_error_type():
    dets = [
        det(1, 1, [0, 0, 100, 100]),  # tp
        det(1, 1, [200, 200, 100, 100]),  # wrong class (sits on the pothole)
        det(1, 1, [0, 0, 100, 100], 0.8),  # second box on the matched crack -> duplicate
        det(2, 1, [25, 25, 50, 50]),  # IoU 1/7 with crack -> localisation
        det(2, 2, [500, 500, 20, 20]),  # nothing there -> background
        det(2, 2, [0, 0, 50, 50], 0.1),  # below score threshold, ignored
    ]
    c = analyse(GT, dets)
    assert c["crack"] == {"tp": 1, "duplicate": 1, "wrong_class": 1, "localisation": 1, "background": 0, "missed": 1}
    assert c["pothole"] == {"tp": 0, "duplicate": 0, "wrong_class": 0, "localisation": 0, "background": 1, "missed": 1}


def test_higher_score_wins_the_match():
    # IoU between the two boxes is ~0.68, so the lower-scored one is a duplicate
    dets = [det(2, 1, [5, 5, 50, 50], 0.6), det(2, 1, [0, 0, 50, 50], 0.95)]
    c = analyse(GT, dets)["crack"]
    assert c["tp"] == 1 and c["duplicate"] == 1 and c["missed"] == 1


def test_no_detections_everything_missed():
    c = analyse(GT, [])
    assert c["crack"]["missed"] == 2 and c["pothole"]["missed"] == 1


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    with pytest.raises(ValueError):
        percentile([], 50)


def test_measure_uses_clock_and_skips_warmup():
    ticks = itertools.count(0, 0.002)  # each clock() call advances 2 ms
    calls = []
    r = measure(lambda: calls.append(1), warmup=3, runs=10, clock=lambda: next(ticks))
    assert len(calls) == 13
    assert r["p50_ms"] == pytest.approx(2.0)
    assert r["fps_p50"] == pytest.approx(500)
