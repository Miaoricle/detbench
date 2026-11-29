"""Draw ground truth vs. one model's predictions for chosen test images.

Picks images by what went wrong (from the same matching rules as
detbench.errors) so the README shows real failure cases, not cherry-picked wins.

  python scripts/draw_examples.py --pred runs/preds/YOLO11n_test.json --out docs/examples --n 3
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from detbench.boxes import iou, xywh_to_xyxy

GT_COLOUR = (255, 255, 255)
PRED_COLOUR = {1: (0, 158, 115), 2: (230, 159, 0), 3: (86, 180, 233), 4: (213, 94, 0)}  # Okabe-Ito


def score_image(gts, dets, thr):
    """(missed, false_positives) at IoU 0.5, class-aware."""
    dets = sorted((d for d in dets if d["score"] >= thr), key=lambda d: -d["score"])
    used, fp = set(), 0
    for d in dets:
        box = xywh_to_xyxy(d["bbox"])
        best, best_j = 0.0, None
        for j, g in enumerate(gts):
            if j not in used and g["category_id"] == d["category_id"]:
                o = iou(box, xywh_to_xyxy(g["bbox"]))
                if o > best:
                    best, best_j = o, j
        if best >= 0.5:
            used.add(best_j)
        else:
            fp += 1
    return len(gts) - len(used), fp


def draw(img_path, gts, dets, names, thr, out_path, size=480):
    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=max(16, im.width // 32))

    def label(xy, text, colour, below=False):
        x, y = xy
        left, t, r, b = d.textbbox((0, 0), text, font=font)
        h = b - t + 4
        y = min(y, im.height - h) if below else max(y - h, 0)
        d.rectangle([x, y, x + r - left + 6, y + h], fill=colour)
        d.text((x + 3, y + 2 - t), text, fill=(0, 0, 0), font=font)

    for g in gts:
        x1, y1, x2, y2 = xywh_to_xyxy(g["bbox"])
        d.rectangle([x1, y1, x2, y2], outline=GT_COLOUR, width=3)
        label((x1, y1), f"GT {names[g['category_id']]}", GT_COLOUR)
    for p in dets:
        if p["score"] < thr:
            continue
        x1, y1, x2, y2 = xywh_to_xyxy(p["bbox"])
        c = PRED_COLOUR.get(p["category_id"], (255, 0, 0))
        d.rectangle([x1, y1, x2, y2], outline=c, width=3)
        label((x1, y2 + 1), f"{names[p['category_id']]} {p['score']:.2f}", c, below=True)
    im.thumbnail((size, size))
    im.save(out_path, quality=85)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True)
    p.add_argument("--data", default="data/rdd_india")
    p.add_argument("--split", default="test")
    p.add_argument("--out", default="docs/examples")
    p.add_argument("--thr", type=float, default=0.25)
    p.add_argument("--n", type=int, default=3)
    a = p.parse_args()

    gt = json.loads(Path(a.data, f"coco/{a.split}.json").read_text())
    names = {c["id"]: c["name"] for c in gt["categories"]}
    gts, dets = defaultdict(list), defaultdict(list)
    for g in gt["annotations"]:
        gts[g["image_id"]].append(g)
    for d in json.loads(Path(a.pred).read_text()):
        dets[d["image_id"]].append(d)

    scored = []
    for info in gt["images"]:
        missed, fp = score_image(gts[info["id"]], dets[info["id"]], a.thr)
        scored.append((info, missed, fp))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    picks = {
        "missed": sorted(scored, key=lambda s: -s[1])[: a.n],
        "false_positive": sorted((s for s in scored if not gts[s[0]["id"]]), key=lambda s: -s[2])[: a.n],
        "good": sorted(
            (s for s in scored if len(gts[s[0]["id"]]) >= 2 and s[1] == 0 and s[2] == 0),
            key=lambda s: -len(gts[s[0]["id"]]),
        )[: a.n],
    }
    for kind, items in picks.items():
        for i, (info, missed, fp) in enumerate(items):
            path = out / f"{kind}_{i + 1}.jpg"
            draw(
                Path(a.data, "images", a.split, info["file_name"]),
                gts[info["id"]],
                dets[info["id"]],
                names,
                a.thr,
                path,
            )
            print(f"{path}: {info['file_name']} missed={missed} false_pos={fp}")


if __name__ == "__main__":
    main()
