"""Small box helpers. All boxes are (x1, y1, x2, y2) in pixels unless noted."""

from __future__ import annotations

from collections.abc import Sequence

BoxXYXY = tuple[float, float, float, float]


def area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two xyxy boxes. Returns 0.0 for empty unions."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def xyxy_to_xywh(box: Sequence[float]) -> list[float]:
    """xyxy -> COCO style [x, y, width, height]."""
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def xywh_to_xyxy(box: Sequence[float]) -> BoxXYXY:
    x, y, w, h = box
    return (x, y, x + w, y + h)


def xyxy_to_yolo(box: Sequence[float], width: int, height: int) -> BoxXYXY:
    """xyxy pixels -> YOLO normalised (cx, cy, w, h)."""
    x1, y1, x2, y2 = box
    return (
        (x1 + x2) / 2 / width,
        (y1 + y2) / 2 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def clip(box: Sequence[float], width: int, height: int) -> BoxXYXY:
    x1, y1, x2, y2 = box
    return (
        min(max(x1, 0.0), width),
        min(max(y1, 0.0), height),
        min(max(x2, 0.0), width),
        min(max(y2, 0.0), height),
    )
