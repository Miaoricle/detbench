"""One evaluator for every model.

Each training library reports mAP its own way, so scores aren't directly
comparable. Every model here exports COCO-format detections
(``[{"image_id", "category_id", "bbox": [x, y, w, h], "score"}]``) for the
same test split and is scored by this one function.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np

STAT_NAMES = ("map", "map50", "map75", "map_small", "map_medium", "map_large")


def _nan_to_none(x: float) -> float | None:
    return None if math.isnan(x) else round(float(x), 4)


def evaluate(gt_json: str | Path, detections: list[dict]) -> dict:
    """COCO bbox evaluation, plus per-class AP and AP50.

    Returns a dict with overall stats and ``per_class``. Classes with no ground
    truth in the split get ``None`` rather than a misleading 0.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(gt_json))
    cats = coco_gt.loadCats(coco_gt.getCatIds())
    cat_names = {int(c["id"]): c["name"] for c in cats}

    if not detections:
        return {
            **dict.fromkeys(STAT_NAMES, 0.0),
            "per_class": {c["name"]: {"ap": 0.0, "ap50": 0.0} for c in cats},
            "num_detections": 0,
        }

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(detections)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    # precision: [iou_thr, recall, category, area_range, max_dets]; -1 = no GT
    precision = ev.eval["precision"]
    per_class = {}
    for k, cat_id in enumerate(ev.params.catIds):
        name = cat_names[int(cat_id)]  # catIds can be numpy ints, which loadCats() silently ignores
        p_all = precision[:, :, k, 0, -1]
        p_50 = precision[0, :, k, 0, -1]
        per_class[name] = {
            "ap": _nan_to_none(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else None,
            "ap50": _nan_to_none(np.mean(p_50[p_50 > -1])) if (p_50 > -1).any() else None,
        }

    stats = {name: _nan_to_none(v) if v >= 0 else None for name, v in zip(STAT_NAMES, ev.stats[:6], strict=True)}
    return {**stats, "per_class": per_class, "num_detections": len(detections)}


def load_detections(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
