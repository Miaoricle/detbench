"""Parse Pascal VOC XML annotations (the format RDD2022 ships in)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from detbench.boxes import BoxXYXY, clip


@dataclass(frozen=True)
class Box:
    label: str
    xyxy: BoxXYXY


@dataclass(frozen=True)
class Annotation:
    filename: str
    width: int
    height: int
    boxes: tuple[Box, ...]


def _num(node: ET.Element | None, tag: str) -> float:
    if node is None:
        raise ValueError(f"missing <{tag}> parent")
    child = node.find(tag)
    if child is None or child.text is None:
        raise ValueError(f"missing <{tag}>")
    return float(child.text.strip())


def parse_voc(source: str | Path) -> Annotation:
    """Parse one VOC XML file (path) or XML string.

    Boxes are clipped to the image and boxes with zero area after clipping are
    dropped. Width/height of 0 are kept as-is so the caller can fill them in
    from the image file.
    """
    if isinstance(source, Path) or (isinstance(source, str) and not source.lstrip().startswith("<")):
        root = ET.parse(source).getroot()
    else:
        root = ET.fromstring(source)

    filename = (root.findtext("filename") or "").strip()
    size = root.find("size")
    width = int(_num(size, "width")) if size is not None else 0
    height = int(_num(size, "height")) if size is not None else 0

    boxes: list[Box] = []
    for obj in root.iter("object"):
        label = (obj.findtext("name") or "").strip()
        bnd = obj.find("bndbox")
        if not label or bnd is None:
            continue
        xyxy = (_num(bnd, "xmin"), _num(bnd, "ymin"), _num(bnd, "xmax"), _num(bnd, "ymax"))
        if width and height:
            xyxy = clip(xyxy, width, height)
        if xyxy[2] - xyxy[0] <= 0 or xyxy[3] - xyxy[1] <= 0:
            continue
        boxes.append(Box(label, xyxy))

    return Annotation(filename, width, height, tuple(boxes))
