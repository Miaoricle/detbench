import json

import pytest

from detbench.evaluate import evaluate


@pytest.fixture
def gt(tmp_path):
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 640, "height": 640},
            {"id": 2, "file_name": "b.jpg", "width": 640, "height": 640},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 100, 100], "area": 10000, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [300, 300, 100, 100], "area": 10000, "iscrowd": 0},
            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [50, 50, 200, 200], "area": 40000, "iscrowd": 0},
        ],
        "categories": [{"id": 1, "name": "D00"}, {"id": 2, "name": "D10"}, {"id": 3, "name": "D40"}],
    }
    path = tmp_path / "gt.json"
    path.write_text(json.dumps(coco))
    return path, coco


def perfect(coco):
    return [
        {"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 0.9}
        for a in coco["annotations"]
    ]


def test_perfect_predictions_score_one(gt):
    path, coco = gt
    r = evaluate(path, perfect(coco))
    assert r["map"] == pytest.approx(1.0)
    assert r["map50"] == pytest.approx(1.0)
    assert r["per_class"]["D00"]["ap"] == pytest.approx(1.0)
    # class with no ground truth is reported as None, not 0
    assert r["per_class"]["D40"]["ap"] is None


def test_no_predictions_scores_zero(gt):
    path, _ = gt
    r = evaluate(path, [])
    assert r["map"] == 0.0
    assert r["num_detections"] == 0


def test_missing_one_class_halves_map(gt):
    path, coco = gt
    dets = [d for d in perfect(coco) if d["category_id"] == 1]
    r = evaluate(path, dets)
    assert r["per_class"]["D00"]["ap"] == pytest.approx(1.0)
    assert r["per_class"]["D10"]["ap"] == pytest.approx(0.0)
    assert r["map"] == pytest.approx(0.5)


def test_shifted_box_passes_at_50_but_not_at_95(gt):
    path, coco = gt
    dets = perfect(coco)
    # shift the D10 box by 20px: IoU = 80*100 / (2*10000 - 8000) = 0.667
    dets[1] = {**dets[1], "bbox": [320, 300, 100, 100]}
    r = evaluate(path, dets)
    assert r["per_class"]["D10"]["ap50"] == pytest.approx(1.0)
    assert r["per_class"]["D10"]["ap"] < 1.0


def test_false_positive_ranked_above_true_positive_lowers_ap(gt):
    path, coco = gt
    dets = perfect(coco) + [{"image_id": 2, "category_id": 2, "bbox": [400, 400, 50, 50], "score": 0.99}]
    r = evaluate(path, dets)
    assert r["per_class"]["D10"]["ap50"] < 1.0
    assert r["per_class"]["D00"]["ap50"] == pytest.approx(1.0)
