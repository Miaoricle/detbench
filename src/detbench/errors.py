"""Break detector mistakes into types, per class.

At a fixed score threshold, each detection is matched greedily (highest score
first) to an unmatched ground-truth box. Unmatched detections are then sorted
into why they failed:

  duplicate     right class and location, but that GT box was already matched
  wrong_class   overlaps (IoU >= match_iou) a GT box of a different class
  localisation  right class, but IoU only between loc_iou and match_iou
  background    doesn't meaningfully overlap anything

Unmatched ground truth boxes are counted as missed.
"""

from __future__ import annotations

from collections import defaultdict

from detbench.boxes import iou, xywh_to_xyxy

ERROR_TYPES = ("tp", "duplicate", "wrong_class", "localisation", "background", "missed")


def analyse(
    gt: dict,
    detections: list[dict],
    score_thr: float = 0.25,
    match_iou: float = 0.5,
    loc_iou: float = 0.1,
) -> dict[str, dict[str, int]]:
    """Return ``{class_name: {error_type: count}}`` for a COCO GT dict and detections."""
    names = {c["id"]: c["name"] for c in gt["categories"]}
    gt_by_img: dict[int, list[tuple[int, tuple]]] = defaultdict(list)
    for a in gt["annotations"]:
        gt_by_img[a["image_id"]].append((a["category_id"], xywh_to_xyxy(a["bbox"])))
    dets_by_img: dict[int, list[dict]] = defaultdict(list)
    for d in detections:
        if d["score"] >= score_thr:
            dets_by_img[d["image_id"]].append(d)

    counts = {n: dict.fromkeys(ERROR_TYPES, 0) for n in names.values()}

    for img in {i["id"] for i in gt["images"]}:
        gts = gt_by_img.get(img, [])
        matched = [False] * len(gts)
        for d in sorted(dets_by_img.get(img, []), key=lambda d: -d["score"]):
            box, cat = xywh_to_xyxy(d["bbox"]), d["category_id"]
            best, best_j = 0.0, -1
            for j, (gcat, gbox) in enumerate(gts):
                if gcat == cat and not matched[j]:
                    o = iou(box, gbox)
                    if o > best:
                        best, best_j = o, j
            if best >= match_iou:
                matched[best_j] = True
                counts[names[cat]]["tp"] += 1
                continue
            other = max((iou(box, gbox) for gcat, gbox in gts if gcat != cat), default=0.0)
            same = max((iou(box, gbox) for gcat, gbox in gts if gcat == cat), default=0.0)
            if same >= match_iou:
                kind = "duplicate"  # good box, but that object was already claimed
            elif other >= match_iou:
                kind = "wrong_class"
            elif same >= loc_iou:
                kind = "localisation"
            else:
                kind = "background"
            counts[names[cat]][kind] += 1
        for (gcat, _), m in zip(gts, matched, strict=True):
            if not m:
                counts[names[gcat]]["missed"] += 1

    return counts
