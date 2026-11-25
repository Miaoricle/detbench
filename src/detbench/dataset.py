"""Turn the raw RDD2022 subset into a fixed train/val/test split.

Outputs (under ``out_dir``):
  images/{split}/*.jpg     hard links (or copies) of the source images
  labels/{split}/*.txt     YOLO labels, one line per box
  coco/{split}.json        COCO ground truth, used by the shared evaluator
  data.yaml                Ultralytics dataset config
  manifest.json            which image went where, plus box counts
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path

from detbench.boxes import area, xyxy_to_xywh, xyxy_to_yolo
from detbench.voc import Annotation, parse_voc

# RDD2022 damage types used in the CRDDC'2022 challenge.
CLASSES: tuple[str, ...] = ("D00", "D10", "D20", "D40")
CLASS_NAMES: dict[str, str] = {
    "D00": "longitudinal crack",
    "D10": "transverse crack",
    "D20": "alligator crack",
    "D40": "pothole",
}
SPLITS = ("train", "val", "test")


def assign_split(name: str, seed: int = 0, ratios: Sequence[float] = (0.7, 0.15, 0.15)) -> str:
    """Deterministically put an image in a split by hashing its name.

    Doesn't depend on file order or Python's RNG, so adding images later never
    moves existing ones between splits.
    """
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64
    edge = 0.0
    for split, r in zip(SPLITS, ratios, strict=True):
        edge += r
        if u < edge:
            return split
    return SPLITS[-1]


def keep_classes(ann: Annotation, classes: Sequence[str] = CLASSES) -> tuple[Annotation, int]:
    """Drop boxes whose label isn't in ``classes``. Returns (annotation, n_dropped)."""
    kept = tuple(b for b in ann.boxes if b.label in classes)
    return replace(ann, boxes=kept), len(ann.boxes) - len(kept)


def to_yolo_lines(ann: Annotation, classes: Sequence[str] = CLASSES) -> list[str]:
    index = {c: i for i, c in enumerate(classes)}
    lines = []
    for b in ann.boxes:
        cx, cy, w, h = xyxy_to_yolo(b.xyxy, ann.width, ann.height)
        lines.append(f"{index[b.label]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def build_coco(anns: Iterable[Annotation], classes: Sequence[str] = CLASSES) -> dict:
    """COCO ground truth. Image ids follow sorted filename order; category ids start at 1."""
    cat_id = {c: i + 1 for i, c in enumerate(classes)}
    images, annotations = [], []
    for img_id, ann in enumerate(sorted(anns, key=lambda a: a.filename), start=1):
        images.append({"id": img_id, "file_name": ann.filename, "width": ann.width, "height": ann.height})
        for b in ann.boxes:
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": img_id,
                    "category_id": cat_id[b.label],
                    "bbox": [round(v, 2) for v in xyxy_to_xywh(b.xyxy)],
                    "area": round(area(b.xyxy), 2),
                    "iscrowd": 0,
                }
            )
    return {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": cat_id[c], "name": c, "description": CLASS_NAMES.get(c, c)} for c in classes],
    }


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.size


def prepare(
    xml_dir: Path,
    image_dir: Path,
    out_dir: Path,
    seed: int = 0,
    classes: Sequence[str] = CLASSES,
) -> dict:
    """Build the split on disk and return the manifest."""
    out_dir = Path(out_dir)
    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "coco").mkdir(parents=True, exist_ok=True)

    per_split: dict[str, list[Annotation]] = {s: [] for s in SPLITS}
    dropped = Counter()
    missing_images = 0

    for xml in sorted(Path(xml_dir).glob("*.xml")):
        ann = parse_voc(xml)
        img = Path(image_dir) / (ann.filename or xml.with_suffix(".jpg").name)
        if not img.exists():
            missing_images += 1
            continue
        if not ann.filename:
            ann = replace(ann, filename=img.name)
        if not (ann.width and ann.height):
            w, h = _image_size(img)
            ann = replace(ann, width=w, height=h)
        for b in ann.boxes:
            if b.label not in classes:
                dropped[b.label] += 1
        ann, _ = keep_classes(ann, classes)

        split = assign_split(ann.filename, seed)
        per_split[split].append(ann)
        _link_or_copy(img, out_dir / "images" / split / ann.filename)
        label_path = out_dir / "labels" / split / (Path(ann.filename).stem + ".txt")
        label_path.write_text("\n".join(to_yolo_lines(ann, classes)), encoding="utf-8")

    for split, anns in per_split.items():
        coco = build_coco(anns, classes)
        (out_dir / "coco" / f"{split}.json").write_text(json.dumps(coco), encoding="utf-8")

    yaml_lines = [
        f"path: {out_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    yaml_lines += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest = {
        "seed": seed,
        "classes": list(classes),
        "dropped_labels": dict(sorted(dropped.items())),
        "missing_images": missing_images,
        "splits": {
            split: {
                "images": len(anns),
                "background_images": sum(1 for a in anns if not a.boxes),
                "boxes": dict(Counter(b.label for a in anns for b in a.boxes)),
                "files": sorted(a.filename for a in anns),
            }
            for split, anns in per_split.items()
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest
