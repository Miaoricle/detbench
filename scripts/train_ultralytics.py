"""Train an Ultralytics model (YOLO11 / RT-DETR) on the prepared split.

python scripts/train_ultralytics.py --model yolo11n.pt --epochs 100 --batch 16
python scripts/train_ultralytics.py --model rtdetr-l.pt --epochs 60 --batch 4
"""

import argparse
import json
import time
from pathlib import Path

from ultralytics import RTDETR, YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", default="data/rdd_india/data.yaml")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--name")
    p.add_argument("--workers", type=int, default=2, help="more than 2 swaps on a 16 GB laptop")
    p.add_argument("--fraction", type=float, default=1.0, help="train on a subset (smoke tests)")
    a = p.parse_args()

    name = a.name or Path(a.model).stem
    model = RTDETR(a.model) if "rtdetr" in a.model else YOLO(a.model)
    t0 = time.time()
    model.train(
        data=a.data,
        epochs=a.epochs,
        batch=a.batch,
        imgsz=a.imgsz,
        project=str(Path("runs").resolve()),  # relative paths get nested under runs/detect/
        name=name,
        exist_ok=True,
        seed=0,
        deterministic=True,
        workers=a.workers,
        patience=30,
        plots=True,
        fraction=a.fraction,
    )
    hours = (time.time() - t0) / 3600
    Path("runs", name, "train_meta.json").write_text(
        json.dumps(
            {"model": a.model, "epochs": a.epochs, "batch": a.batch, "imgsz": a.imgsz, "train_hours": round(hours, 2)}
        )
    )
    print(f"done in {hours:.2f} h -> runs/{name}/weights/best.pt")


if __name__ == "__main__":
    main()
